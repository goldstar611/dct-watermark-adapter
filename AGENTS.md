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
   `data/train.jsonl` + `data/valid.jsonl`. Prefer fenced ```python answers for code
   answers (user flagged prose-only rule answers train#27/28 as inconsistent); tool-use
   rule answers use prose/raw JSON args (no fenced pseudo tool calls), and every answer
   stays self-contained and consistent.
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

## Corpus optimization / maintenance guidance

- Corpus source is the file tree under `corpus/` (do not edit `scripts/build_corpus.py` for
  content and never hand-edit `data/*.jsonl`). `corpus/manifest.yaml` fixes deterministic
  section/item order; each example carries YAML metadata (`id`, `category`, `domain`,
  `split`, `tags`, `origin`, `validation`) as Markdown frontmatter for prompt/answer pairs
  or YAML for generated module params and structured tool messages. Raw `.py` templates
  live in `corpus/watermark_dct/templates/`; tool schemas in `corpus/tool_file/schemas.yaml`
  (shared schemas allowed). Keep non-DCT/tool examples in their unrelated domain; the build
  lints `tool_file` items for watermark/DCT/image terms.
- Rebuild with `uv run python scripts/build_corpus.py` (ensure `/tmp/lenna.png` exists):
  it loads/validates the manifest, runs real grader validation for full/CLI-full/CLI-short
  templates, checks stable IDs, train/valid overlap, duplicates and domain lint, renders
  dynamic teacher prompts/code from `scripts/corpus_generators.py`, and writes
  `data/train.jsonl`/`data/valid.jsonl` in manifest order. Add new examples by creating
  item files and listing them in `manifest.yaml`.
- Keep examples atomic: one independent root cause per DEBUG/SKILL/RULE prompt. Split
  bundled failures (e.g. float-bitwise, payload padding, and bit-count mismatch) into
  focused prompts; keep only a small number of holistic full-script repair examples for
  integration. Group symptoms only when they share one cause, and avoid duplicate prompts
  unless they intentionally cover different validated modules/attacks hidden by the prompt.
- Domain separation: all non-DCT/non-watermark teaching (tool calls, read/write/edit
  workflows, ordinary Python/file skills, rules) must use an unrelated domain such as
  TODO, recipes, garden, notes, or primes. Never use watermarking, DCT, or image terms in
  tool-use examples.
- Validate every cue: quoted tracebacks/errors must actually reproduce; derive `n_blocks`
  and capacity from image shape rather than hardcoding `961` or fixed byte counts; keep
  PSNR/DELTA tables/formulas consistent with reference measurements; use correct APIs
  (`from scipy.fft import dctn, idctn`, `axes=(-2,-1)`, `norm="ortho"`, `np.rint` cast to
  `int` before bitwise ops); explain capacity-derived padding, matching `n_bits`, keyed
  `order[j::n_bits]` repetition, majority vote, true QIM parity (`coef=q*DELTA`, never
  clip `q` to 0/1), UTF-8 length headers, and luma residual reconstruction.
- Tool-use data: use structured assistant `tool_calls` with raw JSON args/empty content,
  no markdown fences in file content, no fenced pseudo tool calls in rule answers, and no
  old names (`read_file`/`write_file`). User prompt files allow opencode `read`, `write`,
  and `edit`; corpus examples train `read`/`write` and literal-whitespace `edit` (exact
  `oldString`/`newString` with full leading indentation and block context; prefer `write`
  for multi-line structural changes).
- After each edit: rebuild, validate full modules through the real grader, check JSONL
  parse/missing-answer/no train-valid overlap, counts/hashes, and max tokens <=1470
  (hard limit 1536); update `AGENTS.md`, `HANDOFF.md`, and `03-iterations.md`. Do not
  start training/eval without user approval or while `mlx_lm.server` is active.

## Layout

- `data/train.jsonl`, `data/valid.jsonl` — current working corpus v11 (130 train / 16
  valid, max 1470 tokens, train sha `268f6a2555921564`, valid sha `66a95ac7ba47e093`;
  iter10 trained on v10 snapshot in `runs/20261229-193536/corpus/`)
- `eval/tasks.py` — `TASKS` (base), `VARIANTS`, `CLI_TASKS`, `EXTENDED_TASKS` (cli longer-message), `SUITES`, `SUITE_INFO`, prompts
- `eval/harness.py` — `grade_task` (function API), `grade_cli_task` (CLI), PSNR/BER, images
- `eval/worker.py` — isolated subprocess runner for function API
- `eval/cli_runner.py` — blocked-import runner for CLI candidates
- `corpus/` — file-based corpus source: `manifest.yaml`, `watermark_dct/` (raw `.py`
  templates, full/cli_full/cli_short YAML params, Markdown skill/debug/rule pairs) and
  `tool_file/` (YAML tool schemas/examples + Markdown rules)
- `scripts/build_corpus.py` — load manifest, validate schema/IDs/splits/duplicates/domain
  lint, run real grader validation, write deterministic JSONL
- `scripts/corpus_generators.py` — dynamic teacher prompt/code generation + grader helpers
- `scripts/train_lora.py`, `configs/lora.yaml` — QLoRA training wrapper (parses TrainUI rows)
- `scripts/run_eval.py` — eval runner (`--suite base|variants|cli`, `--adapter-path`,
  `--tag`, `--only`, `--candidate`, `--max-tokens 4096`)
- `scripts/runlog.py`, `scripts/dashboard.py`, `scripts/make_report.py`
- `static/dashboard.html`, `static/report.html`
- `patches/mlx_lm_system_prompt_cache.patch` — local `mlx_lm.server` prompt-cache patch;
  adds patch-specific `--prompt-cache-two-tier` flag (alias `--prompt-cache-system-only`)
  for pinned system prompts plus evictable regular prompt caches; reapply after `uv sync`
- `runs/<run-id>/` live state, its `corpus/` snapshots, `tasks/` candidates, `work/` grader
  files (git-ignored); `logs/` background logs (git-ignored)
- `lora/`, `models/` (git-ignored)

## Environment

```bash
uv sync                                   # .venv: mlx-lm, numpy, scipy, pillow
python -m mlx_lm.lora ...                 # wrapped by scripts/train_lora.py
# dashboard
nohup uv run python scripts/dashboard.py --port 8765 > logs/dashboard.log 2>&1 &
# restart dashboard after editing scripts/dashboard.py (static/*.html needs no restart)
# OpenAI-compatible server (patched two-tier prompt cache + 8-bit KV; see README)
# Reapply patch after uv sync: patch -p1 -d .venv/lib/python3.12/site-packages < patches/mlx_lm_system_prompt_cache.patch
# --prompt-cache-two-tier is patch-specific (alias --prompt-cache-system-only):
#   tier 1 pins system prompts forever (ignores bytes budget), tier 2 regular prompts
#   evict under --prompt-cache-size/--prompt-cache-bytes; forces sequential requests.
# Do not use --kv-bits 4; 8-bit uses --kv-bits 8 --kv-group-size 64 --quantized-kv-start 5000.
nohup uv run mlx_lm.server --model ./models/Qwen3-4B-Instruct-2507-4bit \
  --adapter-path lora/iter10 --host 127.0.0.1 --port 8080 \
  --prompt-cache-size 4 --prompt-cache-bytes 2G --prompt-cache-two-tier \
  --kv-bits 8 --kv-group-size 64 --quantized-kv-start 5000 \
  --prompt-concurrency 1 --decode-concurrency 1 --prefill-step-size 512 \
  > logs/server-iter10.log 2>&1 &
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
  (`164618`) = **28/28**. Report regenerated.
- Corpus v7 (67/10): added `CLI_DEBUGS[7]` from real iter6 manual failure
  (`h, w = image_array.shape` on RGB `(H, W, 3)` -> `ValueError: too many values to
  unpack`), `CLI_DEBUGS[8]` from the follow-up LLM fix that claimed success but edited the
  wrong function without indentation (`IndentationError`), `CLI_DEBUGS[9]` from a partial
  scipy DCT fix that forgot the `fft` import (`NameError`) and left extract inconsistent,
  and `CLI_DEBUGS[10]` for variant-hunting the same bug repeated in another function,
  plus corresponding requirements in `CLI_RULES`. Tool teaching uses actual `read`/`write`
  names only; edit workflows are taught as read + write with recipe/garden-domain
  examples, and prompt files use `read`/`write`.
- iter7 (804 iters, 2810 s, corpus v7, adapter `lora/iter7`, run `runs/20261229-123229`):
  base 8/8 (`133606`), variants 13/13 (`133839`), cli 6/6 (`134246`), extended 1/1
  (`134556`) = **28/28**. Report regenerated for 28 runs; dashboard renders tool-call
  examples. See `03-iterations.md` for the full per-iteration log.
- iter8 (1104 iters, 3812 s, corpus v8, adapter `lora/iter8`, run `runs/20261229-155950`):
  base 7/8 (`171432`), variants 12/13 (`171704`), cli 6/6 (`172108`), extended 1/1
  (`172415`) = **26/28**. Failures were PSNR margins only at DELTA=30:
  `dct-clean-quality` PSNR 40.64 < 42, `var-24b-quality` PSNR 40.89 < 41 (both exact).
  Report regenerated for 32 runs through iter8.
- iter10 (1500 iters, 6585 s, corpus v10 125/16, adapter `lora/iter10`, run
  `runs/20261229-193536`): base 8/8 (`213848`), variants 12/13 (`214120`), cli 6/6
  (`214522`), extended 1/1 (`214815`) = **27/28**. `dct-clean-quality` now passes
  (DELTA=24, PSNR 42.75); remaining failure `var-24b-quality` PSNR 40.89 < 41 with
  DELTA=30 (exact). Final val loss 0.442. Report regenerated for 36 runs through iter10.
- Working corpus v9 (**108/14**, train sha `f47618dbf01bfc4b`, valid sha
  `90f0b6f07f8ba899`): expanded after iter8 with 8 full modules, new 2-bit/2-coef template
  + 3 modules, 3 CLI full, 4 skills, 2 rules; all full/CLI modules pass real grader; max
  token 1470. Superseded by v10 before training.
- Working corpus v10 (**125/16**, train sha `ecb56dd4730ac70a`, valid sha
  `66a95ac7ba47e093`): audit `04-corpus-audit.md` additions — new `full_capacity` template
  (2 full modules with explicit `N_BITS > n_blocks` guard), new `cli_full_robust` template
  (5 CLI full modules preserving mode/dimensions, cropping odd sizes, rejecting
  `--output == --input`; build also validates them on grayscale/RGBA/odd-size PNGs), new
  `cli_full_repeat` template (2 CLI modules with length header + message repetition and
  majority vote over remaining blocks), 4 unrelated-domain tool-error examples
  (`tool_examples/10-13`: missing/ambiguous oldString, missing read, read→write→verify),
  and 5 CLI debugs (`cli_debugs/30-34`: UTF-8 byte vs char header, escaped quotes/newlines,
  same input/output path, silent over-capacity truncation, corrupt header/wrong key) with
  `CLI_RULES` diagnostics #21-#26. Mode-preservation guidance updated in `cli_skills/03`,
  `skills/17`, `cli_rules/00`; all full/CLI modules pass real grader; max token 1470.
  Trained/evaluated as iter10 (see above). Added `CLI_DEBUGS[35]` for
  `TypeError: only 0-dimensional arrays...` from `int(dct_block[0,0])` on RGB `(8,8,3)`
  blocks; fix 2D luma before DCT, don't remove `int(message_bytes[0])`; diagnostic #27.
  Shortened diagnostics #10/#24-#27 to keep max token 1470.
- Working corpus v11 (**130/16**, train sha `268f6a2555921564`, valid sha
  `66a95ac7ba47e093`): added post-iter10 manual-failure entries `CLI_DEBUGS[36-40]`
  (bytes assigned to uint8 slice -> np.frombuffer; 2-byte header scalar broadcast and
  total-vs-payload length; DCT imported but blocks modified/overwritten spatially;
  float DC floor-div/bitwise TypeError -> cast int(np.rint(...)); single-DC modulo
  folding destroys message -> real bit/QIM spread), plus `CLI_RULES` diagnostic #28
  and updated #14; trimmed diagnostics to keep max token 1470. Not trained yet;
  next fresh train = 130 × 12 = 1560 iters.
- Corpus v8 (trained, 92/10, train sha `5e04ab4734e7e897`, valid sha
  `6aacd698f37eab00`): iter7 manual failures curated and then optimized by a sub-agent audit.
  Failures: `CLI_DEBUGS[13]` `np.fft.dctn` AttributeError; `[14]` constant `[1,1]` +
  threshold garbage extraction; silent exit-0 blank/NUL and order/QIM/float-bitwise issues
  split into atomic items `[15-23]`; corresponding `CLI_RULES` diagnostics. Audit also fixed
  `DEBUGS[0]`/`DEBUGS[3]` prompt accuracy, consistent PSNR/DELTA tables in skills/rules,
  rewrote `CLI_DEBUGS[12]` capacity/QIM guidance, split bundled debugs (old 9→3, 13→4,
  14→2, 15→3), and cleaned `TOOL_RULES[0]`. Tool teaching uses unrelated domains only. Added `CLI_DEBUGS[24]` for
  argparse `--key` wrongly `required=True` (must default 0 on both subcommands) and
  `CLI_DEBUGS[25]` for RGB `(H,W,3)` `fft2` block making `dct_block[0,0] > 1` an ambiguous
  array truth error (use 2D luma + scipy DCT QIM); `CLI_RULES` diagnostics #15/#16. Added
  `CLI_DEBUGS[26]` for wrong global argparse/mode/required `--output` (use subparsers)
  and `[27]` for extract printing `None` (never called extract; main printed
  `args.message`); diagnostics #17/#18. Added rule/prompt requirement: no “simplified”
  extraction/placeholder success claims; embed→extract must round-trip exact message. Added
  `CLI_DEBUGS[28]` for `image_array` undefined in `__main__` (`img_array` defined) and
  `[29]` for broad `except Exception` swallowing NameError onto stdout with exit 0;
  diagnostics #19/#20. Added `tool_file` rule `02_verify_edits_before_claiming` (generic
  compile/IndentationError: trust traceback, re-read context, fix, verify before claiming
  success) and strengthened `CLI_RULES` diagnostic #8 against insisting indentation is
  correct without checking. Added `edit` tool schema + two unrelated-domain structured edit examples
  (`08_edit_recipe_word`, `09_edit_nested_block_indent` preserving 4/8-space nesting), plus
  `tool_rules/03_edit_preserves_whitespace` (exact literal oldString/newString, no auto-indent,
  include full block, prefer write for structural changes); user prompts have edit guard.
  Added unrelated-domain rule `tool_rules/04_when_to_use_try_except`: catch only specific
  expected I/O/parse errors at boundaries; never wrap main logic in broad `except Exception`
  (hides NameErrors/bugs), always stderr + nonzero on error. Added generic unrelated-domain rule
  `tool_rules/05_no_placeholder_returns` forbidding placeholder `return ""` stubs instead
  of implementing the function; no watermark/DCT terms in that rule.
