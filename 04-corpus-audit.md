# Corpus audit: gaps and suggested synthetic data

Date: 2026-12-29. Scope: `corpus/` as of corpus v8 (92 train / 10 valid).

Evidence levels used below:

- **Verified**: read directly from `corpus/manifest.yaml`, the two module templates, or `eval/tasks.py`.
- **Filename only**: inferred from an item's filename; the item body was not read.
- **Unverified**: a candidate gap; the existing YAML/Markdown may already cover it.

## Composition

| Section | Items | Kind |
|---|---|---|
| `full` | 28 | generated from `templates/full_module.py` |
| `full_2bit` | 3 | generated from `templates/full_module_2bit.py` |
| `cli_full` | 7 | generated from `templates/cli_module.py` |
| `cli_short` | 1 | generated from `templates/cli_module.py` |
| `cli_debugs` | 30 | Markdown pairs |
| `skills` | 18 | Markdown pairs |
| `debugs` / `rules` | 5 / 6 | Markdown pairs |
| `cli_skills` / `cli_rules` | 6 / 2 | Markdown pairs |
| `tool_examples` | 10 | structured tool messages |
| `tool_rules` | 6 | Markdown pairs |

- 39 items come from three templates, so the complete-module answers are near-identical
  in algorithm and differ mainly in hyperparameters.
- The manifest lists 122 items against 102 JSONL rows. The difference is not explained
  (not checked).

## Verified gaps

1. **Shape handling.** Both templates reshape with `h // 8` / `w // 8`, so an image whose
   dimensions are not multiples of 8 fails in `_from_blocks` / `_idct_blocks`. The
   function-API grader crops to 248x248, so this is reachable only through the CLI
   contract.
2. **Colour modes.** `templates/cli_module.py` forces `Image.open(...).convert("RGB")`,
   so grayscale and RGBA inputs come out as RGB PNGs. The CLI contract says embed reads
   RGB/RGBA/grayscale. Whether `grade_cli_task` feeds non-RGB inputs was not checked.
3. **No capacity guard in the function-API template.** `templates/full_module.py` has
   none. If `N_BITS` exceeds the block count, `order[j::N_BITS]` is empty for the extra
   bits and they silently extract as 0.
4. **Capacity versus repetition.** `templates/cli_module.py` embeds `16 + cap * 8` bits.
   On 96x96 (144 blocks) and 128x160 (320 blocks) that is exactly one block per bit, so
   there is no majority vote. `templates/full_module.py` sits at the other extreme: a
   fixed short payload repeated over every block. No module balances the two.
5. **Tool errors.** None of the ten `tool_file/tool_examples` filenames suggests a failed
   tool result, for example an `edit` whose `oldString` is missing or a `read` of a
   nonexistent file.

## Candidate gaps (unverified)

- CLI messages that are empty, non-ASCII, or contain quotes or newlines.
- `--output` equal to `--input`, or an over-capacity message.
- `extract` on an unwatermarked image or with the wrong key (corrupt length header).
- Non-default and large keys in complete CLI modules.
- Function-API payload sizes other than 8/16/24/32 bytes (the payload sizes of
  `full/15`-`27` were not checked).
- An alternative embedding scheme in a complete module (all `full` items use one QIM
  template; only `full_2bit` differs).

## Not gaps (do not duplicate)

- **Key handling:** `skills/16_deterministic_keyed_block_order`,
  `cli_debugs/25_after_passing_key_7`.
- **Verify before claiming success:** `tool_rules/02_verify_edits_before_claiming`.
- **Traceback triage:** `cli_debugs/08`, `09`, `28`, `29`.
- **Read-then-edit chains:** `tool_examples/06_edit_recipe_read_write`,
  `tool_examples/09_edit_nested_block_indent`.
- **PSNR/DELTA selection:** `rules/03`, `rules/04`, `skills/10`, `skills/13`.
- **CLI error exit behaviour:** the template already lets exceptions surface on stderr
  with a nonzero exit.

These are confirmed by filename only, apart from the last item, which is in the template code.

## Suggested synthetic data (priority order)

1. **CLI full modules with shape and mode handling (4-6 items).** Keep grayscale and RGBA
   inputs in their original mode, and crop or pad non-multiple-of-8 dimensions while
   writing a PNG of the same dimensions as the input. Validate with the real grader on
   grayscale, RGBA and odd-sized images.
2. **Function-API modules with a capacity check (1-2 items).** Raise a clear error when
   the payload has more bits than the image has blocks, instead of embedding silently.
3. **A capacity-versus-repetition module (1-2 items).** Embed a length header plus the
   message and spend the remaining blocks on repetition with majority voting.
4. **Tool-error examples (4-6 items).** Unrelated domain only. Cover an `edit` whose
   `oldString` is not found, an ambiguous `oldString`, a `read` of a missing file, and the
   recovery turn that re-reads and retries.
5. **CLI debugs for the unverified cases above**, after checking the existing
   `cli_full` / `cli_short` YAML params and `cli_debugs` for overlap first.

## Before generating

- Read the bodies of `skills/14`, `skills/15`, `skills/17`, `cli_skills/02`,
  `cli_skills/03` and `cli_rules/00` to confirm whether shape, mode and capacity are
  already taught as prose (filename only in this audit).
- Check `grade_cli_task` in `eval/harness.py` and `CLI_TASKS` / `EXTENDED_TASKS` in
  `eval/tasks.py` for grayscale, RGBA and odd-sized inputs. If the grader never uses them,
  item 1 is lower priority.
- Reconcile 122 manifest items with 102 JSONL rows.

## Status (2026-12-29)

Addressed in working corpus v10 (124 train / 16 valid, max token 1470, train sha
`9c38ac83b60d31a8`, valid sha `66a95ac7ba47e093`): 5 mode/odd-size-preserving CLI full
modules, 2 header+repetition CLI full modules, 2 capacity-guard full modules, 4
unrelated-domain tool-error examples, and 5 CLI debugs (30-34), all validated by the real
grader/build. The 122-vs-102 manifest/JSONL discrepancy was stale: audit compared the v8
snapshot (92/10 = 102) with the v9 122-item manifest; current data is 140 items.

