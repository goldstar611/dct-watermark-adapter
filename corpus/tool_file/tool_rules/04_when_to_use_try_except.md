---
id: tool_file/tool_rules/04_when_to_use_try_except
category: tool_rule
domain: tool_file
split: train
tags:
- tool_rule
- errors
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
When writing a small Python CLI or file-processing script, when should you use `try`/`except`, and when should exceptions be allowed to propagate? Illustrate with a recipe-file example.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Catch only specific, expected failures that you can handle meaningfully at a boundary, such as:

- `FileNotFoundError` / `PermissionError` (both `OSError`) when opening a user-supplied path
- `json.JSONDecodeError` when parsing user data
- `UnicodeDecodeError` when decoding external text
- `ValueError` when validating user input that you explicitly reject

Do **not** wrap main logic in `except Exception:` or a bare `except:`. It hides bugs such as `NameError`, `TypeError`, `AttributeError`, `IndexError`, and unindented edits, and makes the program exit without exposing the real failure. Do not use `try`/`except` as a substitute for checking code or for silencing failures.

At a CLI boundary, catch only expected errors, print to stderr, and exit nonzero; never print errors to stdout or exit 0:

```python
import json
import sys

def load_recipe(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: could not read {path}: {exc}", file=sys.stderr)
        sys.exit(1)

def main():
    recipe = load_recipe("./recipe.json")
    print(recipe["name"])       # stdout: the result only
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

Use context managers or `finally` for cleanup instead of broad catches. If an error comes from your own code, let the traceback surface so you can see the failing line, fix it, and rerun; do not mask it with a generic error message.
<!-- corpus:answer:end -->
