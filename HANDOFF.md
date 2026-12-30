# HANDOFF — watermark learner state before restart

Last updated: 2026-12-29. See `AGENTS.md` for task contracts, corpus workflow, and
commands; `03-iterations.md` for the per-iteration log.

## Current state

- Latest/best adapter: **iter7** — `lora/iter7`, run `runs/20261229-123229` (804 iters,
  2810 s), **28/28**:
  - base `runs/20261229-133606`: 8/8
  - variants `runs/20261229-133839`: 13/13
  - cli `runs/20261229-134246`: 6/6
  - extended `runs/20261229-134556`: 1/1
- iter8 — `lora/iter8`, run `runs/20261229-155950` (1104 iters, 3812 s, corpus v8
  92/10 snapshot hashes `5e04ab4734e7e897`/`6aacd698f37eab00`), **26/28**:
  - base `runs/20261229-171432`: 7/8 — `dct-clean-quality` failed PSNR 40.64 < 42 with
    exact extraction (candidate used DELTA=30)
  - variants `runs/20261229-171704`: 12/13 — `var-24b-quality` failed PSNR 40.89 < 41
    with exact extraction (candidate used DELTA=30)
  - cli `runs/20261229-172108`: 6/6
  - extended `runs/20261229-172415`: 1/1
- Fresh-adapter rule still applies: train each iteration from the vanilla base, never
  fine-tune the previous adapter.
- Corpus v6 baseline: **60 train / 10 valid**, max token 1470, `max_seq_length: 1536`;
  `runs/20261226-155436/corpus/` has the matching snapshot (train sha256
  `eb8ae7140244bce0`, valid sha256 `81c29220c85c0ea5`).
- Trained **v7 corpus: 67 train / 10 valid**, max token 1470 (train sha256
  `4a6652063ff88c69`, valid sha256 `7874fe88a45142f0`); snapshot in
  `runs/20261229-123229/corpus/`. Built and validated with the real grader.
- Trained **v8 corpus: 92 train / 10 valid**, max token 1470 (train sha256
  `5e04ab4734e7e897`, valid sha256 `6aacd698f37eab00`); trained iter8 snapshot in
  `runs/20261229-155950/corpus/`. Source tree is now file-based under
  `corpus/` (`manifest.yaml` + per-example Markdown/YAML + raw `.py` templates; dynamic
  teacher code in `scripts/corpus_generators.py`), rebuilt deterministically by
  `scripts/build_corpus.py` with identical output hashes. `TOOL_RULES[0]`/`[1]` answers
  now show raw JSON args without markdown-fenced pseudo tool calls. Also aligned the three
  `user_prompt*.txt` files (opencode `read`, `write`, and `edit` allowed; no contradictory
  "no read tool calls") and kept `scripts/tool_harness.py` default `--tools read,write,edit`.
  - Original v8 CLI failure items renumbered after atomic split: `CLI_DEBUGS[13]` from
    `/tmp/watermark_v7.py` `np.fft.dctn` AttributeError; `[14]` from `/tmp/watermark_7_1.py`
    constant `[1,1]` + `>1.0` threshold garbage extraction; `[15-18]` split silent
    blank/NUL bits-vs-bytes/block-index/QIM/RGB issues; `[19-20]` split order-mismatch +
    clipped inverted QIM (`UnicodeDecodeError`, PSNR ~11.8 dB); `[21-23]` split `np.rint`
    float `q & 1` TypeError + padding/bit-count mismatch. Matching `CLI_RULES` diagnostics
    #10-#14; luma residual was correct in the PSNR ~11.8 revision (look was luma
    distortion from forced coefficient levels 0/30/60, not chroma).
  - Sub-agent corpus audit/optimization: fixed `DEBUGS[0]` prompt error and `DEBUGS[3]`
    impossible broadcast snippet (derive `n_blocks` from image shape, no hardcoded 961);
    corrected function-API PSNR/DELTA tables/consistency in `SKILLS[10]`, `SKILLS[13]`,
    `RULES[3]`, `DEBUGS[4]`; made `RULES[1]` use `np.rint`; fixed `CLI_RULES[0]` bullet
    indentation; rewrote `CLI_DEBUGS[12]` capacity-derived payload/n_bits/QIM guidance;
    cleaned `TOOL_RULES[0]` pseudo `<tool_call>`; split old debugs 9→3, 13→4, 14→2, 15→3;
    kept only intentional duplicate-prompt coverage (`clean16_d28`, `synth_d30`,
    `coef32_d30` share generic prompt) and validated all full modules.
  - Added `CLI_DEBUGS[24]` from `/tmp/test/watermark_v7.py`: extract without `--key` failed
    because argparse used `required=True`; contract requires optional integer default 0 in
    both embed/extract. Added `CLI_DEBUGS[25]` from the follow-up with `--key 7`:
    `ValueError: truth value of an array ... ambiguous` at `dct_block[0,0].real > 1` because
    RGB blocks are `(8,8,3)` and `np.fft.fft2` leaves 3 channels; fix converts to 2D luma and
    uses scipy DCT + QIM. `CLI_RULES` diagnostics #15/#16 added.
  - Added `CLI_DEBUGS[26]` from the same script's CLI failures: top-level `mode` + global
    required `--output` produced `required: mode` / extract demands `--output`; fix uses
    subparsers with embed `--input/--output/--message`, extract `--input` only, optional
    `--key` default 0. Added `CLI_DEBUGS[27]`: extract prints `None` because main runs
    `print(args.message)` and never calls extract; fix calls extraction and prints decoded
    UTF-8; embed must store bits. `CLI_RULES` diagnostics #17/#18. Added rule/prompt
    requirement against “simplified” extraction/completion claims without verification.
  - Added `CLI_DEBUGS[28]` from `watermark_v7.py`: `name 'image_array' is not defined`
    because `__main__` defines `img_array`; local function parameter names don't exist in
    caller. Added `CLI_DEBUGS[29]`: broad `except Exception` prints NameError to stdout
    and exits 0; contract requires stderr + nonzero, no masking. Diagnostics #19/#20.
    Current script's indentation compiles; failure is variable scope/error handling.
  - Added unrelated-domain `tool_file/tool_rules/02_verify_edits_before_claiming.md`: after
    an `IndentationError`, do not insist indentation is correct; re-read surrounding
    indentation/whitespace, fix the block or rewrite the file, run py_compile/actual
    command, and verify before claiming success. Strengthened `CLI_RULES` diagnostic #8
    similarly.
  - Added `edit` tool schema (exact literal replacement, no auto-indent/format, exact
    leading whitespace) and two unrelated-domain structured examples (`08_edit_recipe_word`,
    `09_edit_nested_block_indent` with 4-space `elif`/8-space body), plus
    `tool_rules/03_edit_preserves_whitespace`. Updated user prompts with edit-indentation
    guard (manual or full `write`); schema change also changed valid sha to
    `6aacd698f37eab00`. Added `tool_rules/04_when_to_use_try_except`: catch only
    expected I/O/parse errors, not broad `except Exception`; errors stderr/nonzero.
  - Added generic unrelated-domain `tool_rules/05_no_placeholder_returns` after LLM replaced
    undefined `return message` with `return ""`: placeholder return is not an implementation;
    implement the function/actual behavior and verify expected output; no DCT/watermark
    terms in the rule.
- Working **v9 corpus (source expanded, not trained yet)**: **108 train / 14 valid**, max
  token 1470 (train sha256 `f47618dbf01bfc4b`, valid sha256 `90f0b6f07f8ba899`). Added
  8 full modules (high-PSNR DELTA 16, coefficients (1,2)/(3,1), JPEG q70/q80, sigma 3-5),
  new 2-coefficient/2-bit template with 3 validated modules, 3 CLI full modules (DELTA
  20/38, coef (1,2)), 4 skills (crop-to-multiple-of-8, length guard, deterministic keyed
  order, 2D grayscale luma), and 2 rules (PSNR/DELTA tuning, embed/extract symmetry).
  Skipped salt-and-pepper/median (grader lacks attacks) and 224x224/grayscale full modules
  (fixed grader image set; covered by skills). Built/validated with real grader; report
  regenerated for 32 runs through iter8. V9 was superseded by v10 before training.
- Working **v10 corpus (audit additions, not trained yet)**: **125 train / 16 valid**, max
  token 1470 (train sha256 `ecb56dd4730ac70a`, valid sha256 `66a95ac7ba47e093`). Implemented
  `04-corpus-audit.md`: new `full_module_capacity.py` template + 2 full modules with
  explicit `N_BITS > n_blocks` guard (train split); new `cli_module_robust.py` template +
  5 CLI full modules preserving grayscale/RGB/RGBA mode and odd dimensions via crop/paste
  and rejecting `--output == --input`; new `cli_module_repeat.py` template + 2 CLI full
  modules with 2-byte header + repeated message bits/majority over remaining blocks; 4
  structured unrelated-domain tool-error examples (`10_edit_missing_oldstring_recovery`,
  `11_edit_ambiguous_oldstring`, `12_read_missing_file_report` valid,
  `13_read_missing_then_write_verify`); 5 CLI debugs (`30-34`) covering UTF-8 byte length
  vs char count, quoted/newline stdout, same input/output path, over-capacity truncation,
  wrong-key/corrupt header. Updated mode-preservation prose in `cli_skills/03`, `skills/17`,
  `cli_rules/00` and added `CLI_RULES` diagnostics #21-#26. `scripts/corpus_generators.py`
  now runs real-grader checks plus extra grayscale/RGBA/odd-size CLI checks for items with
  `extra_checks: true`. All FULL/FULL_CAPACITY/CLI_FULL robust/repeat modules passed the real
  grader; build wrote 125/16. Updated 2026-12-29 with `CLI_DEBUGS[35]` (TypeError 0-d array from
  RGB 3D block) and diagnostic #27; trimmed diagnostics to keep max 1470. Reconciliation of audit 102 rows vs manifest 122: the audit
  compared the v8 snapshot (92 train/10 valid = 102) with the v9 122-item manifest; current
  v10 is 140 items.
  - Added `CLI_DEBUGS[7]`: iter6 manual run on `static/images/synth-a.png` crashed at
    `h, w = image_array.shape` (`ValueError: too many values to unpack`) because RGB
    `np.array(img)` is `(H, W, 3)`; answer fixes with `shape[:2]` + luma residual.
  - Added `CLI_DEBUGS[8]`: follow-up fresh-context LLM edit claimed success but changed the
    wrong function/indentation, causing `IndentationError` before the script could run;
    answer stresses verifying the edited target function and rerunning the CLI.
  - Added `CLI_DEBUGS[9]`: partial scipy DCT fix called `fft.dctn/idctn` without importing
    `scipy.fft` (NameError) and left extract on `np.fft.dct`/wrong shape; answer covers
    imports, both functions, luma residual, and executing the CLI.
  - Updated `CLI_RULES` with RGB/RGBA/grayscale handling, shape-unpack,
    IndentationError-after-edit, missing-`fft`-import, and variant-hunt diagnostics.
  - Added `CLI_DEBUGS[10]`: user asks to fix a Python file but the identical bug exists
    in a second function (`line.split(",")` unpack in `parse_user` and `parse_item`);
    answer defines **variant hunt** — search whole file, fix all occurrences, re-run.
  - Tool teaching updated: schemas/rules use only actual `read`/`write` names; added
    recipe/garden-domain multi-turn read→write update examples (no edit tool) and a
    read-then-write/variant-hunt rule; `read`/`write` schema descriptions mention the
    sequence. `user_prompt*.txt` now use `read`/`write` too.
- iter7 trained and evaluated **28/28** (all suites pass); iter8 evaluated **26/28**
  (only two PSNR-margin failures at DELTA 30). Report regenerated for **32 runs through
  iter8**. Next: train fresh `lora/iter10` on working v10 (125/16, 125 × 12 = 1500 iters)
  only after user approval. Obsolete `static/report-iter2.html` remains removed.
- Background processes at handoff: no `mlx_lm.server`, training, or eval running; the
  dashboard is running (`pid 35068/35070`, port 8765) and will stop on restart.
- Dashboard corpus rows now render structured `tool_calls` and `tool` results (v7 lines
  63/64 are tool examples, not empty answers).

## Known artifacts and prompts

- `watermark_iter5.py`: known-good standalone CLI artifact from iter5.
- `watermark_v6.py`: the user's current test script; `prompt_v6.txt` is its opencode prompt.
- `user_prompt.txt`, `user_prompt_more_detail.txt`, `user_prompt_less_detail.txt`: three
  prompt variants updated to `watermark_v7.py`; they instruct creating it from scratch
  with `write`/`edit`, forbid `read`/`glob`/`grep`/search/explore/task/web_fetch and
  inspecting existing files or `corpus/` templates, and forbid research/sub-agents.
- `scripts/tool_harness.py`: OpenAI-compatible tool-calling harness for `mlx_lm.server`.
  - Defaults: `--base-url http://127.0.0.1:8080/v1`, `--workdir .` (created; tools are
    sandboxed there), `--max-tokens 4096`, `--temperature 0`, `--max-turns 16`,
    `--tools read,write,edit`.
  - Reads a prompt file relative to the shell cwd; tool paths resolve inside `--workdir`
    (copy/symlink `static/images` there if the prompt uses `./static/images/...`).
  - Tool loop smoke-tested with a mock server (`write` → `edit` → `read` → final). Run
    against a live adapter, e.g.:
    `uv run python scripts/tool_harness.py user_prompt.txt --workdir /tmp/wm_test`
- Corpus tool schemas/examples include `read`, `write`, and `edit`; `edit` is trained as
  exact literal replacement (no auto-indent/format), with full leading whitespace/block
  context and preference for full `write` on structural changes. `TOOL_RULES` and harness
  schemas show raw JSON arguments, not markdown-fenced pseudo tool calls. Keep
  tool examples in an unrelated domain (recipes/garden/notes/code scripts, no watermark
  args).
- OpenAI-compatible server: known-good memory-bounded command is documented in `README.md`
  and `AGENTS.md` (default full-precision KV; no `--kv-bits`; `--prompt-cache-size 4`,
  `--prompt-cache-bytes 4G`, `--prompt-concurrency 1`, `--decode-concurrency 1`,
  `--prefill-step-size 512`). Size/bytes budget covers **stored cache + active KV copy**:
  Qwen3-4B full precision is ~145 KB/token, so a cached ~29k-token prompt is ~4.2 GB and
  needs ~9–10G budget (or context compaction) to survive a reuse request; at 4G the
  server trims/evicts the whole cached sequence. Startup + HTTP endpoint tested; RSS
  ~2.6 GB with iter6 before prompt KV. Prompt cache progress counts new tokens only.
- `/tmp/lenna.png` is required by grading/building; recreate it after restart if missing:
  `cp static/images/lenna.png /tmp/lenna.png`.

## Next steps after restart

1. Restart dashboard:
   `nohup uv run python scripts/dashboard.py --port 8765 > logs/dashboard.log 2>&1 &`
2. Review/continue manual tests on `lora/iter8` with `scripts/tool_harness.py` and the
   prompt variants; log failures/mismatches into the file-based corpus.
3. Curate further v10 failures (current v10 adds capacity-guarded full modules,
   mode/odd-size-preserving CLI modules, repetition CLI modules, tool-error recoveries,
   and new CLI debug/rules coverage):
   - keep unrelated tool examples out of the watermark domain,
   - after edits rebuild with `uv run python scripts/build_corpus.py`, verify counts /
     token max (max 1470, `max_seq_length: 1536`) and hashes.
4. Stop any `mlx_lm.server` before training/eval (16GB single-model limit). Train fresh
   `lora/iter10` from the vanilla base only after the user says go (125 train × 12 = 1500
   iters), then eval `base → variants → cli → extended`, regenerate report, update
   `AGENTS.md` and `03-iterations.md`.

## Manual test findings to curate (iter6 / next corpus)

- `python3 watermark_v6.py embed --input static/images/synth-a.png --message "Hello World" --output v6.png` crashes at `watermark_v6.py:12`:
  `h, w = image_array.shape` -> `ValueError: too many values to unpack (expected 2)`.
  Cause: `np.array(Image.open(...))` for RGB PNG is `(H, W, 3)`, not 2D; fix requires
  luma conversion (`gray = np.asarray(img.convert("L"))` or luma-weighted channels) or
  `img.shape[:2]` plus proper RGB output handling. The script also has deeper flaws to
  address as a CLI debug/full-module example: no length header (pads to fixed 256 bytes),
  no message storage/extraction (extract only reads a DC bit), DC-only modification, and
  no key/block-DCT scheme.
- **Follow-up (LLM "fix" attempt)**: LLM replied "script has been fixed ... handles both
  RGB and grayscale ... preserving channel dimension" but only edited `extract_watermark`
  (added `if len(shape)==3` branch lines 42-57, changed 2D branch to `else` lines 59-73).
  It did **not** touch `embed_watermark`: line 12 still `h, w = image_array.shape` and
  CLI still passes `np.array(img)` unconverted, so the exact original traceback remains
  (verified with `uv run python watermark_v6.py embed ...`: line 120 -> line 12 ValueError).
  The added 3D `extract` branch is also wrong: `np.fft.fft2(block)` on `(8,8,3)` uses
  per-channel default axes, `dct_block[0,0]` is a 3-vector so `dc_value > 1000` would raise
  ambiguous-truth `ValueError`, it extracts no message, and old lines 74-94 are dead code.
  Failure mode for corpus: claims fixed without verifying entry point / patch misses caller
  and crashes; 3D array branch must use `shape[:2]` + luma, not vector `if` comparisons.
- **Second LLM "fix" attempt (fresh context, snapshot sha `491ab4ab842e3aac`)**: claimed
  it updated `h, w = ...` to `h, w, c = image_array.shape` and "h, w = h, w". Actual diff
  only replaced the line inside the `else:` branch of `extract_watermark` (line 59) and
  inserted the replacement **without indentation**, so the file now fails to parse:
  `IndentationError: expected an indented block after 'else' statement on line 58`.
  `embed_watermark` line 12 is still unchanged, and `h, w = h, w` is a no-op. Corpus
  failure mode: claimed edit applied to wrong function/indentation; model must re-read
  edited block and run/parse script before claiming success.
- **Third LLM "fix" attempt (pasted the `np.fft.dct` -> scipy guidance)**: changed embed
  block check to `block.shape == (8, 8, 3)` and called `fft.dctn`/`fft.idctn`, but did not
  import `scipy.fft` (`NameError: name 'fft' is not defined`, line 23); embed now crashes on
  RGB. Extract is unchanged: still checks `block.shape == (8, 8)` (false for RGB) and uses
  nonexistent `np.fft.dct`, so extraction remains broken. It also uses channel mean instead
  of true luma and writes the gray block back to all 3 channels (desaturates/corrupts
  color). Corpus failure mode: partial API/dependency edit; inconsistent embed/extract
  shapes; model must update imports and all call sites, then execute the script.

## Important reminders

- Scope and constraints: Apple silicon M4/16GB, CPU/RAM only; dev base is
  Qwen3-4B-Instruct-2507 MLX 4-bit (`models/`, git-ignored); DWT is out of scope (8x8 DCT
  only). Allowed libs: numpy, scipy, Pillow; cv2/skimage/imageio/matplotlib/torch blocked.
- Project conventions and full contracts: `AGENTS.md`; historical iteration details:
  `03-iterations.md`.
