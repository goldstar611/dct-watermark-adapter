# blank-adapter

Local, RAM-only LLM adapter tooling. See `02-blank-adapter-learner.md` for the plan.

- Base (dev): `models/Qwen3-4B-Instruct-2507-4bit` (MLX 4-bit, not committed)
- Train: `mlx_lm.lora` -> `lora/` (ignored)
- Serve: `mlx_lm.server --adapter-path lora/...` (OpenAI-compatible; see known-good command below)

## Setup

```bash
uv sync
```

## Smoke test

```bash
./scripts/smoke_test.sh
```

## OpenAI-compatible server (known-good, memory-bounded)

Use this full-precision-KV command (swap `--adapter-path` as needed):

```bash
uv run mlx_lm.server \
  --model ./models/Qwen3-4B-Instruct-2507-4bit \
  --adapter-path lora/iter6 \
  --host 127.0.0.1 --port 8080 \
  --prompt-cache-size 4 \
  --prompt-cache-bytes 4G \
  --prompt-concurrency 1 \
  --decode-concurrency 1 \
  --prefill-step-size 512
```

- OpenAI base URL: `http://127.0.0.1:8080/v1`.
- **Do not add `--kv-bits 4`** (or its `--kv-group-size` / `--quantized-kv-start`
  companions). 4-bit KV quantization was observed here to cause low-quality/degenerate
  generations; the default full-precision KV cache is the known-good setting.
- Memory limits: `--prompt-cache-size 4` keeps a few reusable prompt caches (so opencode's
  title/auxiliary requests do not evict the main session cache);
  `--prompt-cache-bytes 4G` trims cached prompt KV to a fixed budget in the batched path
  (`M`/`G` are decimal MB/GB in mlx_lm's parser), while `--prompt-concurrency 1`,
  `--decode-concurrency 1` and `--prefill-step-size 512` bound active batch/prefill
  working memory.
- `--prompt-cache-bytes` covers **stored cache + active request KV copy** (`trim_to(total
  - active)`): Qwen3-4B uses about 145 KB/token, so a ~11k-token prompt is ~1.6 GB and
  ~29k tokens is ~4.2 GB. Reusing that ~4.2 GB cache copies the prefix into active KV,
  so ~4G cannot hold both and trims/evicts the whole cached sequence; use ~9–10G budget
  (if RAM allows) or compact the context. Cache inserts can briefly log above the cap
  because trimming happens on the next request. Prompt progress reports new tokens only.
- Tested with `lora/iter6`: `/v1/models` and `/v1/chat/completions` respond, RSS about
  2.6 GB after loading. Stop the server before training/eval (16 GB machine; one model
  process at a time). Bind to `127.0.0.1`; mlx_lm warns the server has only basic security.

## Layout

- `data/` curated SFT/preference JSONL (committed)
- `eval/` held-out eval suite (committed)
- `scripts/` data curation + training/serving helpers
- `lora/` adapter outputs (ignored)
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
