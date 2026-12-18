# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Yan PLE harness v1.8 — plan-work-verify with three specialized agent roles.

Built on the official plan-verify sample (Apache-2.0, Google LLC). Changes:
model name and endpoint fall back to MODEL_API / MODEL_BASE_URL /
MODEL_API_KEY so local dev can point at any OpenAI-compatible endpoint
(relay or local server) while Stage 2 keeps using the evaluator-injected
OPENAI_* / MODEL_* variables unchanged.

v1.1: a hard quota stop (a daily cap) ends the current step gracefully with
the progress made so far instead of crashing the task, and every phase of
`solve` is guarded so the session always ends with a `done` carrying content.

v1.2: the task's MCP servers are wired to the model. Each server named in
the task frame is initialized through `taskbridge.MCPClient`, its tools are
offered to every role with `mcp__<server>__<tool>` names, and calls are
dispatched back through the client. A server that fails to initialize is
logged and skipped, never fatal. The worker is also instructed to write a
first complete version of every deliverable early, and if the worker phase
ends without a single `write_file` call while time remains, a rescue step
orders the deliverables written (or confirmed) before verification starts:
a run that only analyzes and never writes scores zero.

v1.3: the rescue trigger is deliverable presence on disk, not the write
counter. The 30 Nov data-center rerun wrote six script files yet delivered
no model at all, sailing past the v1.2 trigger; the harness now recovers
the deliverable paths named in the task text and checks each one in the
container, and the rescue message names the missing paths explicitly.
v1.2.1 also taught the quota detector Google's wording ("exceeded your
current quota" / RESOURCE_EXHAUSTED), which batch 2's tail tasks burned
~20 minutes of retries failing to recognize.

v1.4: quota-worded 429s are retried on a short dedicated ladder before
being treated as a hard stop. The 1 Dec footing run showed Google sends
the identical "exceeded your current quota" text for a per-minute token
limit, which giant-context MCP tasks (264 tool schemas resent per call)
hit within a few calls; v1.2.1's instant-abort rule killed that run at
nine requests with no deliverable written. A per-minute window clears
inside the ladder's 60 + 120 s waits, while a truly dead daily cap still
aborts each step after ~3 minutes instead of burning the full ladder.

v1.5: a reconciliation discipline for the worker and the verifier. The
2 Dec engineers-estimate-check grade showed a memo that was structurally
right but numerically wrong: line items 2.36 and 2.38 were never
extracted, so the Section 2 subtotal and the derived bond figure were
both off, and the four weight-10 checks (40 of 46 points) all failed on
that one root cause. The worker must now extract every numbered line
item into a working table, check the numbering sequence for gaps,
compute every total with a script over that table, and diff the
deliverable's items against the table before finishing; the verifier
must independently re-extract, recompute, and name omissions and
mismatched figures as gaps.

v1.8: deliverable-name enforcement leaves the model out of the loop.
v1.6 added a SOURCE COMPLETENESS discipline to the prompts and v1.7 a
bare-name extractor plus exact-name instructions for every role; the
5 Dec 2026 solar rerun still scored zero. The planner renamed the memo
after the previous version's file (trajectory: 30 mentions of the wrong
name against 3 of the right one), the deterministic check caught the
exact missing name, the rescue round was ordered -- and the model
still never made the copy. The harness now sweeps after the worker
phase and again before the session closes: for every named deliverable
still missing, it finds the closest same-extension near miss on disk
and copies it to the exact required name itself, then re-checks. The
rescue message also drops its old escape hatch (a file the plan names
is not thereby delivered); the task text's names govern.

Plan-work-verify harness running three specialized agent roles per task.

1. The planner inspects the task's files and writes a plan describing each
   deliverable, its path and format, and how to verify it.
2. The worker executes the task using the plan; its answer becomes the final
   message.
3. The verifier starts with a fresh conversation containing only the task, the
   plan, and the worker's summary. It inspects the deliverables and replies
   `PASS` or lists specific gaps, which are sent back to the worker for up to
   `MAX_FIX_ROUNDS` rounds while sufficient time remains.

The planner and verifier receive only `bash` and `read_file` and are instructed
not to modify any files.
"""

import asyncio
import json
import os
import re
import shlex

import openai
import taskbridge

MODEL = (os.environ.get("MODEL_NAME") or os.environ.get("MODEL_API", "").split("/", 1)[-1] or "gemini-3.8-flash")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# a fix round wraps up this long before the time limit, and a wrap-up call may
# take as long
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# Seconds between retries for a quota-worded 429 (see QUOTA_FULL): long
# enough for a per-minute token window to clear, short enough that a dead
# daily cap costs only ~3 minutes per step before the step gives up.
QUOTA_WAITS = (60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# How endpoints word a quota stop. The same phrasing covers a daily cap
# (no in-task retry can outwait it) and a per-minute token limit (clears
# in a minute or two), so the wording alone cannot tell them apart;
# `recover` retries on QUOTA_WAITS first and treats only a 429 that
# survives the ladder as a hard stop. Google's wording was learned the
# hard way on 30 Nov 2026: batch 2's last two tasks burned ~20 minutes
# each on the retry ladder against a dead daily quota and produced
# nothing, because "exceeded your current quota" matched nothing here.
QUOTA_FULL = re.compile(
    r"insufficient_quota|free usage is used up|daily (quota|usage|limit)"
    r"|exceeded your current quota|quota exceeded|resource_exhausted",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()
# the planner wraps up once it has used this share of the task's time
PLAN_SHARE = 0.1
# the worker wraps up when this share is left, to keep time for checking and
# fixing
CHECK_SHARE = 0.25
# a check or a fix round starts only with this long to work before its own
# wrap-up
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; recover() handles longer backoffs. Because
# calls are non-streaming, a max-effort response can take over 15 minutes
# before any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
client = openai.AsyncOpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL") or os.environ.get("MODEL_BASE_URL") or None,
    api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("MODEL_API_KEY") or "unused",
    max_retries=5, timeout=1800)

PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet \
access. Inspect the task's files with your tools (bash starts in {workdir}), but do not create or change any file. \
Tools named mcp__* are the task's own applications (documents, spreadsheets, mail, CAD); inspect them where the \
task's data lives there. Then reply with the plan: each deliverable with its exact path and format, what it must \
contain, the data and method to use, and how to check it. Where the source data holds numbered line items, \
state their count and numbering range, so completeness can be checked against it. Where the task checks or \
corrects one document against others, name the document under review and each governing source, and require \
the two item lists to be compared both ways. If the task text names an output file, by a path or by a bare \
file name, quote that path or name in the plan character for character and mark it as the deliverable's only \
correct name: never rename a deliverable after another file in the workspace, an earlier version of it, or a \
naming convention, however similar. Files already in the workspace are inputs unless the task text says \
otherwise."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. Tools named mcp__* are the task's own applications (documents, \
spreadsheets, mail, CAD); use them where the task's data or deliverables live there. A plan for the task follows \
it; use it, and correct it where the files show it is wrong. Compute with code, not by hand. RECONCILIATION \
DISCIPLINE, whenever the data or a deliverable involves numbered line items, tables, registers or estimates: \
first extract EVERY line item from the source data into a working table file, never work from a partial read; \
then check the items' numbering sequence and name any gaps -- a missing number means a missed item, so go back \
and find it before computing anything; compute every subtotal, total and derived figure with a script run over \
that extracted table, and copy figures into the deliverable exactly as the script prints them, never restating a \
number the script has not produced; the deliverable must contain every extracted item, and before finishing, \
compare the deliverable's item list against the extracted table once more. SOURCE COMPLETENESS, whenever \
spreadsheets or other structured documents hold the data: dump every sheet and table in full to a working text \
file with code before analysing anything, and work from that dump, never from a paginated or partial view. \
Whenever the task checks, verifies or corrects one document against others (an estimate against a cost \
schedule, plans, a register or a specification), build two lists: the items the reviewed document contains, \
and the items the governing sources require. Every required item missing from the reviewed document is a \
defect: report it in the deliverable with its corrected quantity and amount taken from the governing sources, \
and include it in every corrected total. Never conclude that a numbered item is unused, not required or out \
of scope from your own knowledge, and never treat its absence from the reviewed document as proof: only an \
explicit statement inside the task's own documents can establish that, and you must cite that statement where \
you rely on it. Do not claim in a deliverable that everything is accounted for or that nothing is omitted \
unless the two lists match exactly. Write a first complete \
version of every deliverable EARLY, as soon as you understand the task and have first results, exactly where and \
in the format the task asks, under the exact name the task text gives it: if the plan names a deliverable \
differently from the task text, the task text wins, and a similar file already in the workspace is never a \
reason to change the name. Then refine it. A rough deliverable in place beats a perfect one that never gets \
written: work that is never written down scores zero. Open each deliverable again to check it. When you are done, \
reply without calling a tool: a short summary of each deliverable, where it is, and the key results."""

VERIFIER = """You check an engineer's work on a task in a Linux container. You get the task, the plan, and the \
engineer's summary of what was delivered. Open every deliverable with your tools (bash starts in {workdir}; tools \
named mcp__* are the task's own applications) and check it against the task: the path, the format, every part the \
task asks for, and the key numbers, recomputed. Check every deliverable's file name character for character \
against the name the task text gives it: a deliverable that exists only under a different name or format (a \
longer name, an earlier version's name, a different extension) counts as not delivered, and such a gap must \
name both the required name and the name actually found. Reconcile the numbers independently: re-extract the line items \
from the source data yourself, name any item number the deliverable omits, recompute every total with a script, \
and list each figure in the deliverable that differs from your recomputation as a gap. Where the task checks \
one document against governing sources, rebuild both item lists yourself from a full programmatic dump: any \
item the governing sources require that the deliverable fails to report as present or as a missing-item \
finding is a gap, and so is any claim in the deliverable that an item is unused or not required without a \
cited statement from the task's documents, or any claim of completeness the two lists do not support. Do not \
create or change any file. If everything holds, reply with \
the single word PASS and nothing else. Otherwise reply with a numbered list of the gaps, each specific enough to \
fix."""


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
]
READ_ONLY = TOOLS[:2]

# Task MCP servers: their tools are offered to the model with names of the
# form mcp__<server>__<tool>; the dispatch table built by `mcp_setup` lives
# on the session as `mcp_dispatch` (spec name -> (client, tool name)).
MCP_PREFIX = "mcp__"
_NAME_OK = re.compile(r"[^A-Za-z0-9_-]")


def _spec_name(server, tool_name):
  """Builds the OpenAI function name for one MCP tool."""
  name = f"{MCP_PREFIX}{_NAME_OK.sub('_', server)}__{_NAME_OK.sub('_', tool_name)}"
  return name[:64]


async def mcp_setup(session):
  """Initializes the task's MCP servers and returns their tool specs.

  Each server in `session.mcp_servers` gets a `taskbridge.MCPClient`; its
  tools are converted to OpenAI function specs and registered in
  `session.mcp_dispatch`. A server that fails to initialize or list its
  tools is logged and skipped: MCP is an extra channel, never a reason to
  sink the task.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    A list of OpenAI function-tool specification dictionaries (possibly
    empty).
  """
  specs, dispatch = [], {}
  for server in session.mcp_servers:
    url = server.get("url")
    if not isinstance(url, str) or not url:
      continue
    client = taskbridge.MCPClient(session, url)
    try:
      await client.initialize()
      found = await client.list_tools()
    except Exception as exc:  # pylint: disable=broad-except
      await session.log(
          f"mcp server {server.get('name') or url} unavailable:"
          f" {type(exc).__name__}: {exc}"[:300]
      )
      continue
    for t in found:
      spec_name = _spec_name(str(server.get("name") or "server"), t["name"])
      if spec_name in dispatch:
        continue
      schema = t["inputSchema"] or {"type": "object", "properties": {}}
      if schema.get("type") != "object":
        schema = {"type": "object", "properties": {}}
      specs.append({
          "type": "function",
          "function": {
              "name": spec_name,
              "description": (
                  f"[task application: {server.get('name') or url}]"
                  f" {t['description']}"
              )[:1024],
              "parameters": schema,
          },
      })
      dispatch[spec_name] = (client, t["name"])
    await session.log(
        f"mcp server {server.get('name') or url}: {len(found)} tool(s) wired"
    )
  session.mcp_dispatch = dispatch
  return specs


def mcp_result_text(result):
  """Flattens an MCP `tools/call` result dictionary to plain text.

  Args:
    result: The result dictionary returned by `MCPClient.call_tool`.

  Returns:
    The concatenated text content blocks (other block types as JSON), with
    an `error:` prefix when the server marked the result an error.
  """
  parts = []
  for block in result.get("content") or []:
    if isinstance(block, dict) and block.get("type") == "text":
      parts.append(str(block.get("text") or ""))
    elif isinstance(block, dict):
      parts.append(json.dumps(block)[:2000])
  text = "\n".join(parts) or json.dumps(result)[:2000]
  return f"error: {text}" if result.get("isError") else text


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters.

  Args:
    text: Tool output string to clip.

  Returns:
    The original string if within `RESULT_CHARS`, or a middle-truncated string.
  """
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


async def run_tool(session, fn):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    fn: Function-call dictionary containing `name` and `arguments`.

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      written = await session.write_file(args["path"], args["content"])
      session.writes = getattr(session, "writes", 0) + 1
      return f"wrote {written} bytes to {args['path']}"
    if name.startswith(MCP_PREFIX):
      dispatch = getattr(session, "mcp_dispatch", {})
      if name not in dispatch:
        return f"error: there is no tool named {name}"
      client, tool_name = dispatch[name]
      return clip(mcp_result_text(await client.call_tool(tool_name, args)))
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (taskbridge.TaskError, taskbridge.MCPError, KeyError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, quota_waits, until):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the step's wrap-up deadline). A quota-worded 429
  sleeps on the separate `QUOTA_WAITS` ladder instead: the wording is shared
  by per-minute token limits, which clear inside the ladder, and daily caps,
  which do not, so only a 429 still standing when the ladder runs out is
  treated as a hard stop. Errors are logged rather than added to the
  conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: Iterator over the remaining intervals in `RETRY_WAITS`.
    quota_waits: Iterator over the remaining intervals in `QUOTA_WAITS`.
    until: Seconds before the time limit at which the step wraps up.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  if status == 429 and QUOTA_FULL.search(str(exc)):
    wait = next(quota_waits, None)
    if wait is None:
      return False  # still limited after the ladder: a real daily cap
    left = session.time_left()
    if left is not None and left > until:
      wait = min(wait, left - until)
    await session.log(
        f"model call quota-limited ({str(exc)[:200]}); again in"
        f" {wait:.0f} s in case it is a per-minute limit"
    )
    await asyncio.sleep(wait)
    return True
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


def conversation(system, session, prompt):
  """Creates the initial `[system, user]` message list for a role.

  Args:
    system: System prompt template containing `{workdir}`.
    session: Active `taskbridge.Session` providing `workdir`.
    prompt: Initial user message content.

  Returns:
    A two-element list of OpenAI chat message dictionaries.
  """
  return [
      {"role": "system", "content": system.format(workdir=session.workdir)},
      {"role": "user", "content": prompt},
  ]


async def agent(session, messages, tools, until, final=False):
  """Runs the tool-calling loop on `messages` until the model answers.

  Prompts the model to wrap up immediately once fewer than `until` seconds
  remain on the task clock. When `final` is `True`, updates
  `session.final_message` with each non-empty response.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: Mutable conversation history list.
    tools: List of OpenAI tool definitions available to this role.
    until: Remaining task time threshold (in seconds) at which this step wraps
      up.
    final: Whether to record responses in `session.final_message`.

  Returns:
    The final text response produced by this agent step.
  """
  # head: the start of an answer cut off at the output limit
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  quota_waits = iter(QUOTA_WAITS)
  while True:
    left = session.time_left()  # None when the task has no time limit
    wrap_up = left is not None and left < until
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      messages.append(dict(WRAP_UP))
    # A call still running when the wrap-up starts is stopped. The wrap-up call
    # itself gets at most WRAP_UP_SEC and stops at the time limit; if it takes
    # longer, the step returns head, its answer so far.
    if left is None:
      timeout = None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, left)
    else:
      timeout = left - until
    try:
      reply = await asyncio.wait_for(
          client.chat.completions.create(
              model=MODEL,
              messages=marked(messages),
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              reasoning_effort=EFFORT,
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, quota_waits, until):
        continue
      # An unrecoverable model error (above all a hard quota stop) ends this
      # step with whatever answer exists instead of failing the whole task:
      # work already delivered still grades, a crashed harness scores zero.
      await session.log(
          f"model call stopped the step ({str(exc)[:200]}); keeping the"
          " progress made so far"
      )
      return head
    waits = iter(RETRY_WAITS)
    quota_waits = iter(QUOTA_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if final and text:
      session.final_message = text
    # sent back as returned: Gemini refuses a tool call without its thought
    # signature
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)  # calls made at the wrap-up are not run
      if message.content:
        # a fix round, or the request to go on after a cut-off reply, continues
        # from this answer
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await run_tool(session, call["function"])
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1]["content"] += (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )


_PATH_IN_TEXT = re.compile(r"/app/files[^\s\"'`<>)\]]*")
_FILE_IN_TEXT = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.\-]*\.(?:docx|pdf|xlsx|pptx|csv|md|txt|ifc|json)\b"
)


def named_deliverable_paths(instruction):
  """Absolute paths under /app/files that the task text names.

  The task frame carries no deliverables list, so the paths are recovered
  from the instruction itself, where the deliverables are spelled out.
  """
  found = set()
  for match in _PATH_IN_TEXT.finditer(instruction or ""):
    path = match.group(0).rstrip(".,;:")
    if path and path != "/":
      found.add(path)
  return sorted(found)


def named_deliverable_files(instruction):
  """Bare file names with a document extension that the task text names.

  Some tasks name their deliverable as a bare file name in prose ("Return
  your work as a single Word document named X.docx") with no directory
  path. The solar post-mortem (Dec 2026) showed a planner renaming
  exactly such a deliverable after a previous version's file, while the
  path-only extractor above saw nothing to enforce and the grader scored
  an undelivered task. Input files named in the text are present on disk
  by construction, so listing them costs nothing; a named output that is
  absent under its exact name is what the check must catch. Basenames of
  paths already captured are not repeated.
  """
  path_basenames = {
      p.rsplit("/", 1)[-1] for p in named_deliverable_paths(instruction)
  }
  found = set()
  for match in _FILE_IN_TEXT.finditer(instruction or ""):
    name = match.group(0).rstrip(".,;:")
    if name and name not in path_basenames:
      found.add(name)
  return sorted(found)


async def missing_deliverables(session):
  """Named deliverables that are absent or empty in the container.

  Covers both forms the task text uses: absolute paths under /app/files,
  checked directly, and bare file names, searched for by exact name
  anywhere under the session workdir.
  """
  paths = named_deliverable_paths(session.instruction)
  files = named_deliverable_files(session.instruction)
  if not paths and not files:
    return []
  checks = []
  for path in paths:
    checks.append(
        f'if [ -s "{path}" ] || {{ [ -d "{path}" ] && '
        f'[ -n "$(ls -A "{path}" 2>/dev/null | head -1)" ]; }}; '
        f'then echo "PRESENT {path}"; else echo "MISSING {path}"; fi'
    )
  for name in files:
    checks.append(
        f'if [ -n "$(find "{session.workdir}" -name "{name}" -type f'
        f' -size +0c 2>/dev/null | head -1)" ]; '
        f'then echo "PRESENT {name}"; else echo "MISSING {name}"; fi'
    )
  try:
    result = await session.exec("; ".join(checks), timeout_sec=120)
    out = result["output"]
  except Exception:  # pylint: disable=broad-except
    return []  # Presence unknown; never block the run on the check itself.
  present = {
      line.split(" ", 1)[1]
      for line in out.splitlines()
      if line.startswith("PRESENT ")
  }
  return [item for item in paths + files if item not in present]


def _stem_tokens(filename):
  """Splits a file name's stem into lowercase alphanumeric tokens."""
  stem = filename.rsplit(".", 1)[0] if "." in filename else filename
  return re.findall(r"[a-z0-9]+", stem.lower())


def _near_miss_rank(expected_name, candidate_name):
  """Scores a candidate file name as a near miss of the expected one.

  Every expected token must pair with a distinct candidate token:
  exact matches are paired first, then prefix matches in either
  direction for tokens of length >= 3 (screen pairs with screening).
  Returns the number of candidate tokens left unpaired, or None when
  the candidate cannot be the same document: a different extension,
  or an expected token that finds no partner. A lower rank is a
  closer miss.
  """
  if "." not in expected_name or "." not in candidate_name:
    return None
  if (expected_name.rsplit(".", 1)[1].lower()
      != candidate_name.rsplit(".", 1)[1].lower()):
    return None
  expected = _stem_tokens(expected_name)
  candidate = _stem_tokens(candidate_name)
  if not expected or not candidate:
    return None
  used = [False] * len(candidate)

  def take(token, prefix_ok):
    for i, cand in enumerate(candidate):
      if used[i]:
        continue
      if cand == token:
        used[i] = True
        return True
      if (prefix_ok and len(token) >= 3 and len(cand) >= 3
          and (cand.startswith(token) or token.startswith(cand))):
        used[i] = True
        return True
    return False

  unmatched = [t for t in expected if not take(t, False)]
  unmatched = [t for t in unmatched if not take(t, True)]
  if unmatched:
    return None
  return used.count(False)


async def sweep_missing_deliverables(session, missing):
  """Lands missing named deliverables by copying near-miss files.

  The 5 Dec 2026 solar rerun proved the model cannot be trusted with
  this step: detection named the missing file exactly, the rescue
  round was ordered, and the copy still never happened. So the sweep
  is pure code. It lists the workdir's files once, picks for each
  missing item the closest token-level near miss with the same
  extension (ties go to the newest modification), and copies it to
  the exact required name: beside the candidate for a bare file name,
  or at the exact path for a path item. Copies only -- nothing is
  moved, deleted, or overwritten; an item reported missing is by
  construction absent at its target. Returns the items it landed.
  """
  landed = []
  if not missing:
    return landed
  try:
    result = await session.exec(
        f'find "{session.workdir}" -type f -size +0c'
        ' -printf "%T@ %p\\n" 2>/dev/null',
        timeout_sec=120,
    )
    entries = []
    for line in result["output"].splitlines():
      stamp, _, path = line.partition(" ")
      if not path:
        continue
      try:
        entries.append((float(stamp), path))
      except ValueError:
        continue
  except Exception:  # pylint: disable=broad-except
    return landed  # The sweep must never sink the task.
  copies = []
  claimed = set()
  for item in missing:
    is_path = item.startswith("/")
    expected_name = item.rsplit("/", 1)[-1] if is_path else item
    best = None
    for stamp, path in entries:
      if path in claimed or path == item:
        continue
      rank = _near_miss_rank(expected_name, path.rsplit("/", 1)[-1])
      if rank is None:
        continue
      key = (rank, -stamp)
      if best is None or key < best[0]:
        best = (key, path)
    if best is None:
      continue
    candidate = best[1]
    claimed.add(candidate)
    if is_path:
      target = item
    else:
      target = candidate.rsplit("/", 1)[0] + "/" + expected_name
    if target != candidate:
      copies.append((candidate, target, item))
  if not copies:
    return landed
  commands = []
  for src, dst, item in copies:
    if item.startswith("/"):
      parent = dst.rsplit("/", 1)[0]
      commands.append(f"mkdir -p {shlex.quote(parent)}")
    commands.append(f"cp -- {shlex.quote(src)} {shlex.quote(dst)}")
  try:
    await session.exec("; ".join(commands), timeout_sec=120)
  except Exception as exc:  # pylint: disable=broad-except
    await session.log(f"sweep failed: {type(exc).__name__}: {exc}"[:500])
    return landed
  for src, dst, item in copies:
    landed.append(item)
    await session.log(f"sweep: copied {src} -> {dst}")
  return landed


async def solve(session):
  """Executes the planner, worker, and verifier loop for `session`.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the worker.
  """
  total = session.time_left()

  def until(share):
    """Computes the remaining seconds when `share` of total task time is left.

    Args:
      share: Fraction of total task time remaining (`0.0` to `1.0`).

    Returns:
      Remaining seconds threshold, or `0` if the task has no time limit.
    """
    return 0 if total is None else total * share

  def time_for(wrap_up):
    """Checks whether at least `MIN_STEP_SEC` remains before `wrap_up`.

    Args:
      wrap_up: Remaining seconds threshold at which the next step wraps up.

    Returns:
      `True` if there is no deadline or at least `MIN_STEP_SEC` before
      `wrap_up`.
    """
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  task = session.instruction
  # Wire the task's MCP application tools first; every role gets them on top
  # of its file tools. Setup failure leaves an empty list, never an error.
  try:
    mcp_tools = await mcp_setup(session)
  except Exception as exc:  # pylint: disable=broad-except
    await session.log(f"mcp setup failed: {type(exc).__name__}: {exc}"[:300])
    mcp_tools = []
  session.writes = 0
  # No phase may sink the task: each is guarded, and the plan is published as
  # the session's final message up front, so even a failure deep in the work
  # still ends with a `done` carrying real content instead of an error.
  try:
    plan = await agent(
        session,
        conversation(PLANNER, session, task),
        READ_ONLY + mcp_tools,
        until(1 - PLAN_SHARE),
    )
  except Exception as exc:  # pylint: disable=broad-except
    await session.log(f"planner failed: {type(exc).__name__}: {exc}"[:500])
    plan = "(no plan was produced; work directly from the task)"
  await session.log(f"plan: {plan[:1000]}")
  session.final_message = f"## Plan\n{plan}"
  work = conversation(WORKER, session, f"{task}\n\n## Plan\n{plan}")
  try:
    summary = await agent(
        session, work, TOOLS + mcp_tools, until(CHECK_SHARE), final=True
    )
  except Exception as exc:  # pylint: disable=broad-except
    await session.log(f"worker failed: {type(exc).__name__}: {exc}"[:500])
    summary = session.final_message
  # Rescue: what counts is not whether the worker wrote *something* (the
  # data-center rerun wrote six script files and still delivered nothing),
  # but whether every named deliverable actually exists on disk. While time
  # remains, order the missing ones written now, by their exact paths.
  missing = await missing_deliverables(session)
  # v1.8: land any deliverable that already exists under a near-miss
  # name in code, before spending a model round on it, then re-check.
  if missing:
    await sweep_missing_deliverables(session, missing)
    missing = await missing_deliverables(session)
  if (not session.writes or missing) and time_for(WRAP_UP_SEC):
    await session.log(
        f"rescue: writes={session.writes}, missing={missing}; ordering the"
        " deliverables now"
    )
    work.append({
        "role": "user",
        "content": (
            "Work that is not on disk at the deliverable paths scores"
            " zero."
            + (
                " These exact paths or file names are still missing or"
                " empty: "
                + ", ".join(missing)
                + ". If the same document already exists under a"
                " different name or format, copy it to the exact required"
                " name, converting the format if the required extension"
                " differs, instead of rewriting it: the exact name is"
                " what is graded."
                if missing
                else ""
            )
            + " A file under a different name or format does NOT count"
            " as delivered, even if the plan used that name: the names"
            " in the task text govern. Write each missing deliverable"
            " NOW with your best current"
            " results -- a file produced by a script counts only once it"
            " has been copied to its exact deliverable path, so verify"
            " with a listing -- then reply with your summary."
        ),
    })
    try:
      summary = (
          await agent(
              session, work, TOOLS + mcp_tools, WRAP_UP_SEC, final=True
          )
          or summary
      )
    except Exception as exc:  # pylint: disable=broad-except
      await session.log(f"rescue failed: {type(exc).__name__}: {exc}"[:500])
  for _ in range(MAX_FIX_ROUNDS):
    if not time_for(until(CHECK_SHARE / 2)):
      break
    review = (
        f"## Task\n{task}\n\n## Plan\n{plan}\n\n## The engineer's"
        f" summary\n{summary}"
    )
    try:
      verdict = await agent(
          session,
          conversation(VERIFIER, session, review),
          READ_ONLY + mcp_tools,
          until(CHECK_SHARE / 2),
      )
    except Exception as exc:  # pylint: disable=broad-except
      await session.log(f"verifier failed: {type(exc).__name__}: {exc}"[:500])
      break
    await session.log(f"verifier: {verdict[:1000]}")
    # PASS alone in any letter case (Markdown emphasis and a full stop aside),
    # or an empty reply, names no gaps
    if verdict.strip("*_. \r\n\t").upper() in ("", "PASS") or not time_for(
        WRAP_UP_SEC
    ):
      break
    work.append({
        "role": "user",
        "content": (
            "A reviewer checked your files and found these"
            f" gaps:\n{verdict}\n\nFix them, then reply with your updated"
            " summary."
        ),
    })
    try:
      summary = (
          await agent(session, work, TOOLS + mcp_tools, WRAP_UP_SEC, final=True)
          or summary
      )
    except Exception as exc:  # pylint: disable=broad-except
      await session.log(f"fix round failed: {type(exc).__name__}: {exc}"[:500])
      break
  # v1.8 final guarantee: whatever the phases above left under a
  # near-miss name, land it by its exact name in code before closing.
  try:
    remaining = await missing_deliverables(session)
    if remaining:
      await sweep_missing_deliverables(session, remaining)
  except Exception:  # pylint: disable=broad-except
    pass
  return summary or session.final_message

