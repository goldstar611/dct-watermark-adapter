---
id: tool_file/tool_rules/02_verify_edits_before_claiming
category: tool_rule
domain: tool_file
split: train
tags:
- tool_rule
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
You edited `recipe_tool.py` and told the user the change succeeded. The user runs `python3 -m py_compile recipe_tool.py` and gets:

```
File "recipe_tool.py", line 14
    for item in items:
    ^
IndentationError: expected an indented block after 'if' statement on line 12
```

You reply that the indentation is correct. What should you do instead?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Do not argue with or override the compiler/runtime output. The traceback is authoritative evidence that the file is invalid; the edit either landed at the wrong nesting level or the replacing block lost its indentation.

Instead:

1. Read the exact target region with enough surrounding lines to see the enclosing `def`/`if`/`else`/`for` block and its indentation.
2. Fix the body indentation so every statement is consistently nested under the header, or rewrite the complete file with `write` if the edit is tangled.
3. Run `python3 -m py_compile recipe_tool.py` and the actual command again. Check the exit status and output before telling the user it works.
4. If it still fails, inspect the new error and repeat; if you cannot verify, report the exact remaining failure rather than claiming success.

Never repeat the same edit blindly or insist the indentation is correct without checking it. Verify every occurrence of the affected pattern, then confirm success from the compile/run result.
<!-- corpus:answer:end -->
