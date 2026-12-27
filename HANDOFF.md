# HANDOFF — watermark learner state before restart

Last updated: 2026-12-26. See `AGENTS.md` for task contracts, corpus workflow, and
commands; `03-iterations.md` for the per-iteration log.

## Current state

- Latest/best adapter: **iter6** — `lora/iter6`, run `runs/20261226-155436` (720 iters,
  2522 s), **28/28**:
  - base `runs/20261226-163642`: 8/8
  - variants `runs/20261226-163912`: 13/13
  - cli `runs/20261226-164313`: 6/6
  - extended `runs/20261226-164618`: 1/1
- Fresh-adapter rule still applies: train each iteration from the vanilla base, never
  fine-tune the previous adapter.
- Corpus reset to **v6: 60 train / 10 valid**, max token 1470, `max_seq_length: 1536`.
  `runs/20261226-155436/corpus/` has the matching snapshot:
  - train sha256 `eb8ae7140244bce0`
  - valid sha256 `81c29220c85c0ea5`
  - `scripts/build_corpus.py` was rolled back to this v6 state; a rebuild reproduces
    `runs/20261226-155436/corpus/` exactly.
- The v7 redo is intentionally **not started**; build the next corpus from fresh manual
  test findings when the user asks.
- Report: `static/report.html` regenerated for the 24 runs through iter6. Obsolete
  `static/report-iter2.html` was removed earlier and its tab removed from
  `static/dashboard.html`.
- Background processes at handoff: no `mlx_lm.server`, training, or eval running; the
  dashboard was running (`pid 84041/84043`, port 8765) and will stop on restart.

## Known artifacts and prompts

- `watermark_iter5.py`: known-good standalone CLI artifact from iter5.
- `watermark_v6.py`: the user's current test script; `prompt_v6.txt` is its opencode prompt.
- `user_prompt.txt`, `user_prompt_more_detail.txt`, `user_prompt_less_detail.txt`: three
  prompt variants updated to `watermark_v6.py`. They refer to `write_file`/`read_file`,
  while the tool harness and corpus use `write`/`read`; align these names in the next
  corpus/prompt pass.
- `scripts/tool_harness.py`: OpenAI-compatible tool-calling harness for `mlx_lm.server`.
  - Defaults: `--base-url http://127.0.0.1:8080/v1`, `--workdir .` (created; tools are
    sandboxed there), `--max-tokens 4096`, `--temperature 0`, `--max-turns 16`,
    `--tools read,write,edit`.
  - Reads a prompt file relative to the shell cwd; tool paths resolve inside `--workdir`
    (copy/symlink `static/images` there if the prompt uses `./static/images/...`).
  - Tool loop smoke-tested with a mock server (`write` → `edit` → `read` → final).
    Run against a live adapter, e.g.:
    `uv run python scripts/tool_harness.py user_prompt.txt --workdir /tmp/wm_test --tools read,write,edit`
- Corpus tool schemas/examples currently cover only `read` and `write`; `edit` has no
  schema or example yet. Add `edit` coverage in the v7 redo if the harness/opencode surface
  uses all three tools.
- `/tmp/lenna.png` is required by grading/building; recreate it after restart if missing:
  `cp static/images/lenna.png /tmp/lenna.png`.

## Next steps after restart

1. Restart dashboard:
   `nohup uv run python scripts/dashboard.py --port 8765 > logs/dashboard.log 2>&1 &`
2. Manually test `lora/iter6` with `scripts/tool_harness.py` (all three tools) and the
   three user prompt variants. Log real failures/mismatches; do not train yet.
3. When the user asks to redo v7, curate a fresh v7 corpus from those findings:
   - align prompt/tool names (`write_file`/`read_file` → `write`/`read`),
   - add `edit` schema + tool examples/diagnostics if the 3-tool harness is the target,
   - add any PSNR/DELTA/payload-length/CLI failures observed on iter6,
   - keep all answers self-contained fenced Python and unrelated tool examples out of the
     watermark domain.
4. Rebuild with `uv run python scripts/build_corpus.py`; rebalance the valid split there
   if desired; record counts/hashes.
5. Stop any `mlx_lm.server` before training/eval (16GB single-model limit). Train fresh
   `lora/iter7` from the vanilla base only after the user says go, then eval
   `base → variants → cli → extended`, regenerate report, update `AGENTS.md` and
   `03-iterations.md`.

## Important reminders

- Scope and constraints: Apple silicon M4/16GB, CPU/RAM only; dev base is
  Qwen3-4B-Instruct-2507 MLX 4-bit (`models/`, git-ignored); DWT is out of scope (8x8 DCT
  only). Allowed libs: numpy, scipy, Pillow; cv2/skimage/imageio/matplotlib/torch blocked.
- Project conventions and full contracts: `AGENTS.md`; historical iteration details:
  `03-iterations.md`.
