# listy-ple-v1 — PLE agent harness

Plan → work → verify harness for the Kaggle "Agent Harness on
Physical-Engineering's Last Exam" competition, built on the official
`plan-verify` sample submission (Apache-2.0).

## How it works
1. **Planner** (read-only tools) inspects the task files and writes a plan:
   each deliverable, exact path/format, method, and how to check it.
2. **Worker** (bash/read/write) executes the plan, computing with code,
   writing deliverables, and re-opening them to check.
3. **Verifier** (read-only, fresh conversation) inspects the deliverables
   against the task and replies `PASS` or a numbered gap list; gaps go back
   to the worker for up to 2 fix rounds, all inside a time budget derived
   from the task's `agent_timeout_sec`.

## Model configuration
No keys in the repo. The evaluator injects `MODEL_NAME`, `OPENAI_BASE_URL`,
`OPENAI_API_KEY` (and `MODEL_*` mirrors). For local dev only, the harness
also falls back to `MODEL_BASE_URL` / `MODEL_API_KEY`, so any
OpenAI-compatible endpoint can be used; switch the Stage 2 model by editing
`model_api` in `submission.yaml` only.

## Files
- `serve.py` — entry point (WebSocket server via `taskbridge.run`)
- `harness.py` — planner/worker/verifier loop, retries, context trimming
- `taskbridge.py` — official serve-protocol implementation (Google)
- `artifacts/` — dev-set outputs from `eval/run.py` (generated, not yet run)
