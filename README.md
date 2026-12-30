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

The local prompt-cache patch is required for the two-tier cache options below. Apply it
after every `uv sync` (which restores unpatched `mlx-lm`):

```bash
patch -p1 -d .venv/lib/python3.12/site-packages < patches/mlx_lm_system_prompt_cache.patch
```

Use this command (swap `--adapter-path` as needed; tested with `lora/iter10`):

```bash
uv run mlx_lm.server \
  --model ./models/Qwen3-4B-Instruct-2507-4bit \
  --adapter-path lora/iter10 \
  --host 127.0.0.1 --port 8080 \
  --prompt-cache-size 4 \
  --prompt-cache-bytes 2G \
  --prompt-cache-two-tier \
  --kv-bits 8 --kv-group-size 64 --quantized-kv-start 5000 \
  --prompt-concurrency 1 \
  --decode-concurrency 1 \
  --prefill-step-size 512
```

- OpenAI base URL: `http://127.0.0.1:8080/v1`.
- **Patch-specific option:** `--prompt-cache-two-tier` (`--prompt-cache-system-only` is a
  deprecated alias). Tier 1 pins every cached system-prompt segment permanently: it is
  never evicted by `--prompt-cache-size`, `--prompt-cache-bytes`, prefix cleanup, or
  `trim_to`. Tier 2 caches regular prompts/rolling conversation prefixes with no-copy
  reuse and evicts them under the normal `--prompt-cache-size` / `--prompt-cache-bytes`
  rules. Tier-1 entries do not count toward those budgets and are not capped; each
  distinct system prompt remains pinned until the server restarts, so watch memory.
  This mode forces sequential (non-batched) requests and disables batching.
  `--prompt-cache-system-count` is accepted for compatibility but ignored.
- **KV quantization:** `--kv-bits 8 --kv-group-size 64 --quantized-kv-start 5000` is the
  current 8-bit test setting (quantization starts after token 5000). **Do not use
  `--kv-bits 4`**: 4-bit KV quantization was observed here to cause low-quality/degenerate
  generations. If 8-bit output quality is unsatisfactory, remove all three KV-quantization
  flags to fall back to full-precision KV (default behavior).
- Memory limits: in two-tier mode, `--prompt-cache-size 4` and `--prompt-cache-bytes 2G`
  bound only tier-2 regular entries (`M`/`G` are decimal MB/GB in mlx_lm's parser);
  pinned system prompts are extra and unbounded. `--prompt-concurrency 1`,
  `--decode-concurrency 1` and `--prefill-step-size 512` bound active prefill/working
  memory. Restart the server to clear pinned prompts.
- KV sizing: Qwen3-4B full precision uses about 145 KB/token (`2 × 36 layers × 8 KV heads
  × 128 head_dim × 2 bytes`); 8-bit quantization is roughly half after the first 5000
  tokens. In unpatched/upstream mode `--prompt-cache-bytes` covers **stored cache + active
  request KV copy** (`trim_to(total - active)`), so a ~29k-token prompt needs ~9–10G budget
  (or context compaction) to survive reuse; in two-tier mode pinned system entries are
  excluded from eviction and regular entries reuse caches in place.
- Tested with `lora/iter10`: `/v1/models` and `/v1/chat/completions` respond; stop the
  server before training/eval (16 GB machine; one model process at a time). Bind to
  `127.0.0.1`; mlx_lm warns the server has only basic security.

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
