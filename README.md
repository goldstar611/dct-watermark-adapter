# blank-adapter

Local, RAM-only LLM adapter tooling. See `02-blank-adapter-learner.md` for the plan.

- Base (dev): `models/Qwen3-4B-Instruct-2507-4bit` (MLX 4-bit, not committed)
- Train: `mlx_lm.lora` -> `lora/` (ignored)
- Serve: `mlx_lm.server --adapter-path lora/...` (OpenAI-compatible)

## Setup

```bash
uv sync
```

## Smoke test

```bash
./scripts/smoke_test.sh
```

## Layout

- `data/` curated SFT/preference JSONL (committed)
- `eval/` held-out eval suite (committed)
- `scripts/` data curation + training/serving helpers
- `lora/`, `qlora/` adapter outputs (ignored)
- `models/` downloaded weights (ignored)

## Live progress dashboard

Start the server (stays up until killed):

```bash
uv run python scripts/dashboard.py --port 8765   # http://127.0.0.1:8765
```

Producers append structured events to `runs/<run-id>/` via `scripts/runlog.py`:

```python
from runlog import RunLog
log = RunLog(stage="eval")
log.set_status(total=10, message="running eval...")
log.note("agent note visible in the page")
log.event(stage="eval", item_id="task-01", ok=True, score=1.0, ms=950, output="...")
```

The page polls `/api/state` every second: stage/message, progress bar, pass/fail chips,
agent notes, and a clickable event feed (click a row to expand the full output). It shows
a green "live" dot while the newest run was written to within the last 8s.
Producers run detached (`nohup ... &`) writing to `logs/`.

## Eval: 8x8 DCT invisible watermarking

Task contract and ladder are in `02-blank-adapter-learner.md`. The model writes
`watermark.py` with `embed(img, payload, key)` / `extract(img, key)`; hidden grader
(`eval/harness.py`) runs embed and extract in separate subprocesses and checks PSNR,
exact clean recovery, and BER after JPEG/noise attacks. `/tmp/lenna.png` is cropped to
248x248; synthetic images are generated in the harness.

```bash
# full vanilla baseline (logs live to dashboard, candidates saved in runs/<id>/tasks/)
nohup uv run python scripts/run_eval.py --tag baseline > logs/eval-baseline.log 2>&1 &

# subset while iterating
nohup uv run python scripts/run_eval.py --tag baseline --only dct-clean-basic,dct-jpeg-80 > logs/eval-subset.log 2>&1 &

# grade a fixed candidate file (harness sanity check)
uv run python scripts/run_eval.py --candidate /tmp/candidate.py --tag refcheck
```

Results: `runs/<run-id>/results.json`, per-task candidate code in `runs/<run-id>/tasks/`.
