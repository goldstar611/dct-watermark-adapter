# AGENTS.md

## Project

CPU/RAM-only LLM tooling on Apple silicon (M4, 16GB): refusal editor + "blank adapter"
Learner. Read these first for full context:

- `02-blank-adapter-learner.md` — live corrections loop for a fresh LoRA adapter; task
  ladder and grading rules.
- `01-refusal-editor.md` — second idea (heretic-like abliteration without GPU).
- `03-iterations.md` — per-iteration training/eval log, corpus versions/shas, failures,
  and the planned iter4 tool-calling + read/write-tool corpus work (user request).
- `HANDOFF.md` — current state before restart: iter6 results, corpus split, tool harness,
  prompts, and next actions.

Scope: dev base is Qwen3-4B-Instruct-2507 MLX 4-bit (`models/Qwen3-4B-Instruct-2507-4bit`,
git-ignored). A scaled-up Qwen4-35B-A3B run is deferred to a non-MLX environment.

DWT is explicitly out of scope (8x8 DCT only).

## Task contracts (frozen per suite)

### `base` / `variants` — function API, in-memory (added iter1/iter2)

Model writes `watermark.py` with `embed(img, payload: bytes, key: int) -> uint8 ndarray` and
`extract(img, key) -> bytes`. Hidden grader runs embed/extract in separate subprocesses
(`eval/worker.py`), arrays passed via `.npy`, checks PSNR + exact/BER under clean, JPEG,
Gaussian noise, synthetic-image and keyed tasks. PNG round-trip is not exercised here.

### `cli` — CLI program with file I/O (added iter3, user-requested scope expansion)

User request: "write a python program ... to embed a customizable message into an image ...
invisible watermark using DCT ... output must be a valid image file format ... input and
output image file paths must be user controlled via arguments." The trigger was a failed
prompt asking the model to produce a `watermark.py` CLI; it regressed to base habits
(`np.fromfile` on PNG → 1D array IndexError, no DCT, `np.savez` output, no extract).

Contract (`eval/tasks.py: CLI_PROMPT`, `eval/tasks.py: CLI_TASKS`):

```
python watermark.py embed --input IN.png --output OUT.png --message "TEXT" [--key INT]
python watermark.py extract --input OUT.png [--key INT]
```

- `embed` reads PNG (RGB/RGBA/grayscale), writes a valid PNG of the same dimensions to
  `--output`, never modifies `--input`. `extract` prints the exact message and nothing else
  to stdout. `--key` defaults to 0 and must be used consistently.
- Variable-length UTF-8 messages: at least 12 bytes on 96x96, at least 25 bytes on 128x160
  (store length inside watermark; teacher uses 2-byte big-endian header + zero pad).
- Invisibility: PSNR(input, output) >= prompt threshold (37-39 dB in current CLI tasks).
- `embed`/`extract` run in separate subprocesses; exit 0 on success, errors to stderr.
- Allowed third-party libs: **numpy, scipy, Pillow**. Blocked by AST check + runtime import
  blocker (`eval/cli_runner.py`): cv2/OpenCV, skimage, imageio, matplotlib, torch. User is
  fine with scipy and PIL (they are fast/lightweight); cv2 is out because it is a heavy
  compiled wheel and the model reached for it on the first CLI attempt.
- Grader (`eval/harness.py: grade_cli_task`) checks: no banned imports, embed exit 0, input
  untouched, output exists and is a valid PNG, same shape, PSNR, extract exit 0, exact stdout
  message.

## Iteration process (keep doing this after every training)

1. Inspect failures from `runs/<id>/results.json` and `runs/<id>/progress.jsonl`; record
   findings in run `notes.md`.
2. Curate failure modes into `scripts/build_corpus.py` (source of truth). Categories:
   `FULL`/`CLI_FULL` complete modules, `SKILLS`/`CLI_SKILLS` snippets, `DEBUGS`/`CLI_DEBUGS`
   broken-code + fix, `RULES`/`CLI_RULES` checklists. Full modules are validated by the
   real grader at build time; rebuild with `uv run python scripts/build_corpus.py` →
   `data/train.jsonl` + `data/valid.jsonl`. Prefer fenced ```python answers everywhere
   (user flagged prose-only rule answers train#27/28 as inconsistent); keep every answer
   self-contained and in the same format.
3. Each iteration trains a fresh adapter from the vanilla base on the **full accumulated
   corpus** (never fine-tune the previous adapter): `train_lora.py` snapshots
   `data/*.jsonl` + config into `runs/<train-run>/corpus/` and records `adapter`+`corpus`
   sha in status. Use `--iters = 12 * train_count` (e.g. v3 44 train → 528 iters, ~27 min
   at ~3 s/iter).
4. Eval the new adapter on all suites (`base`, `variants`, `cli`, `extended`) — and keep old runs.
5. Regenerate `static/report.html` with `make_report.py` (keeps all runs as columns; each
   suite section shows the scope at the time).
6. Dashboard corpus tab groups examples by iteration snapshot with `+N new` diffs vs the
   previous snapshot; current unarchived `data/` appears as "current data/ (not trained yet)".
7. Continue looping: inspect new failures (base/variants regressions + CLI failures), add
   corpus items, train next iteration, update dashboard/report. User wants continued
   dashboard updates after each training iteration.
8. User explicitly asked to keep the old report and annotate scope; don't drop earlier runs.

## Layout

- `data/train.jsonl`, `data/valid.jsonl` — current corpus (v3: 44 train / 9 valid, max 1470
  tokens)
- `eval/tasks.py` — `TASKS` (base), `VARIANTS`, `CLI_TASKS`, `EXTENDED_TASKS` (cli longer-message), `SUITES`, `SUITE_INFO`, prompts
- `eval/harness.py` — `grade_task` (function API), `grade_cli_task` (CLI), PSNR/BER, images
- `eval/worker.py` — isolated subprocess runner for function API
- `eval/cli_runner.py` — blocked-import runner for CLI candidates
- `scripts/build_corpus.py` — corpus source + teacher templates + build-time validation
- `scripts/train_lora.py`, `configs/lora.yaml` — QLoRA training wrapper (parses TrainUI rows)
- `scripts/run_eval.py` — eval runner (`--suite base|variants|cli`, `--adapter-path`,
  `--tag`, `--only`, `--candidate`, `--max-tokens 4096`)
- `scripts/runlog.py`, `scripts/dashboard.py`, `scripts/make_report.py`
- `static/dashboard.html`, `static/report.html`
- `runs/<run-id>/` live state, `corpus/` snapshots, `tasks/` candidates, `work/` grader files
  (git-ignored); `logs/` background logs (git-ignored)
- `lora/`, `models/` (git-ignored)

## Environment

```bash
uv sync                                   # .venv: mlx-lm, numpy, scipy, pillow
python -m mlx_lm.lora ...                 # wrapped by scripts/train_lora.py
# dashboard
nohup uv run python scripts/dashboard.py --port 8765 > logs/dashboard.log 2>&1 &
# restart dashboard after editing scripts/dashboard.py (static/*.html needs no restart)
# train (fresh adapter, detached)
nohup uv run python scripts/train_lora.py --tag iter3 --iters 528 \
  --adapter-path lora/iter3 > logs/train-iter3.log 2>&1 &
# eval (detached; run after training)
nohup uv run python scripts/run_eval.py --suite base --tag iter3 --adapter-path lora/iter3 \
  > logs/eval-iter3-base.log 2>&1 &
nohup uv run python scripts/run_eval.py --suite cli --tag iter3 --adapter-path lora/iter3 \
  > logs/eval-iter3-cli.log 2>&1 &
uv run python scripts/run_eval.py --candidate /tmp/candidate.py --tag refcheck
uv run python scripts/make_report.py
```

- `/tmp/lenna.png` is 250x250 → `eval/harness.py` crops to 248x248. Synthetic images are
  deterministic: synth-a 128x128, synth-b 96x96, synth-c 128x160.
- Training config: QLoRA rank 8, dropout 0.02, scale 20, 16 layers, batch 1, lr 1e-4,
  max_seq_length 1536, steps_per_report 10, steps_per_eval 50, val_batches -1, seed 42.
  CLI teacher fits in 1470 tokens; corpus v4 tool-call example needs 1614 -> max_seq_length 2048.

## Dashboard / report

- `http://127.0.0.1:8765` live page: runs, stage/progress, notes, feed, corpus tab
  (grouped by iteration snapshot with NEW diffs, split filter + search), report links.
- Report cards show suite, adapter, training run, corpus sha, eval run, scope; sections
  show scope history.
- Producer API (`scripts/runlog.py`): `RunLog`, `set_status`, `note`, `event`; launch long
  producers with `nohup ... > logs/<name>.log 2>&1 &`.

## Status (as of iter3 training)

- iter1 (400 iters, corpus v1 25/7, snapshot not archived): base 7/8 (PSNR 40.64 < 42).
- iter2 (464 iters, corpus v2 29/7, sha train 85ee8915a82a1827 valid 2cadd6c85d6d6925):
  base 8/8, variants 13/13, vanilla variants 0/13. Fresh adapter each time.
- Corpus v3: 44 train / 9 valid — added CLI scope (4 full CLI modules validated on
  lenna/96x96/128x160, 6 CLI skills, 5 CLI debugs incl. `np.fromfile` failure and cv2
  ban, 2 CLI rules) and reformatted rules with fenced code.
- iter3 (528 iters, corpus v3, adapter `lora/iter3`, run `runs/20261226-124935`): base 7/8,
  variants 11/13, cli 6/6, extended 1/1 (25/28; failures were PSNR-margin regressions).
- iter4 (612 iters, corpus v4 51/10, adapter `lora/iter4`, run `runs/20261226-134016`):
  base 7/8, variants 9/13, cli 0/6, extended 0/1. Failures: clean/high-PSNR PSNR margins
  (DELTA 34/38) and CLI code collapse from JSON-escaped watermark tool example.
- Corpus v5 (58 train / 10 valid, max token 1470, max_seq_length 1536): tool examples
  moved to unrelated domain (`primes.py`, `TODO.txt`, no watermark in tool args), fixed
  DELTA skill table, added 3 low-DELTA clean modules, short-prompt CLI module, red-cast
  wrong-inverse and duplicate-print CLI debugs. iter5 (696 iters, 2369 s, run `runs/20261226-145305`): base 8/8,
  variants 12/13 (only var-noise-1 PSNR 38.45<40 with DELTA=40), cli 6/6, extended 1/1
  (27/28). Script artifact: `watermark_iter5.py`.
- Corpus v6 (60/10): added validated `noise1_d30` full module (sigma 1 + PSNR>=40) and long
  DELTA-selection skill Q&A.
- iter6 (720 iters, 2522 s, corpus v6, adapter `lora/iter6`, run `runs/20261226-155436`):
  base 8/8 (`163642`), variants 13/13 (`163912`), cli 6/6 (`164313`), extended 1/1
  (`164618`) = **28/28**. Report regenerated. Next: manual opencode/harness prompt and
  tool test; then prepare the next corpus from real failures (v7 redo requested later).
- Note: mlx_lm.server + opencode tool calls currently put markdown fences into file content
  (adapter learned fenced chat answers; corpus has no tool-call examples). User requested
  this for the NEXT training iteration: add read/write tool + tool calling examples to
  corpus v4 (plus iter3 PSNR-margin regression fixes). See `03-iterations.md` for the plan
  and the full per-iteration log.
