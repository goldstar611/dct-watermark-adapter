---
id: tool_file/tool_rules/05_no_placeholder_returns
category: tool_rule
domain: tool_file
split: train
tags:
- tool_rule
- implementation
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A Python recipe CLI has:

```python
def format_recipe(recipe):
    """Return 'name (N ingredients)' for a recipe dict."""
    # TODO parse the recipe
    return ""
```

The assistant is asked to fix the incomplete function. It changes the body to:

```python
return ""
```

and says the issue is fixed. Why is this not a fix, and what should the assistant do instead?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`return ""` is a placeholder stub, not an implementation. It silently makes the function return an empty string for every input, so the CLI appears to succeed while producing the wrong result (for example `format_recipe({"name": "Soup", "ingredients": ["water", "salt"]})` must return `"Soup (2 ingredients)"`, not `""`).

Do not "fix" an undefined variable or `NameError` by returning `""`, `None`, `0`, or another placeholder; that hides the missing logic and masks real errors. Implement the actual behavior:

```python
def format_recipe(recipe):
    name = recipe["name"]
    count = len(recipe.get("ingredients", []))
    return f"{name} ({count} ingredients)"
```

Validate the input (`KeyError`/`TypeError` should surface or be handled with a clear error), run the function on representative inputs, and check the exact expected output before claiming success. Never return an empty placeholder or offer a working version later; either implement the function or raise/report a real error.
<!-- corpus:answer:end -->
