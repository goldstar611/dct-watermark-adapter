---
id: tool_file/tool_rules/03_edit_preserves_whitespace
category: tool_rule
domain: tool_file
split: train
tags:
- tool_rule
- edit
- indentation
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
When using the `edit` tool on a Python file, what must `oldString` and `newString` contain, and what does `edit` not do with indentation? Show the correct way to change a line inside a nested `if` block in `./garden.py` (for example, changing `"weekly"` to `"daily"`).
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`edit` performs an exact literal replacement:

- `oldString` must match the file text exactly, including all leading spaces and line breaks; otherwise the tool returns an error (or replaces only when it is unique unless `replaceAll` is set).
- `newString` is inserted verbatim. The tool does **not** auto-indent, format, reflow, or infer the surrounding Python block.
- Every line of `newString` must carry its complete leading whitespace. Include enough surrounding context in `oldString` (the full block or adjacent lines) so the match is unique and the nesting depth is unambiguous.
- For multi-line structural changes or whenever the indentation context is uncertain, prefer `write` with the complete updated file instead of `edit`.

For a nested block at 4 spaces, the body must be at 8 spaces:

```python
# garden.py (relevant block):
#     if kind == "herb":
#         water = "weekly"

oldString = '    if kind == "herb":\n        water = "weekly"\n'
newString = '    if kind == "herb":\n        water = "daily"\n'
```

After editing, check the actual file (or run `python3 -m py_compile garden.py` and the command) before claiming success. If the compiler reports an `IndentationError`, trust it: re-read the parent header's indentation and rewrite the full block or file; do not insist the indentation is correct.
<!-- corpus:answer:end -->
