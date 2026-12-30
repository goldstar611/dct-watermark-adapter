---
id: tool_file/tool_rules/01_when_you_need_to_change_an
category: tool_rule
domain: tool_file
split: train
tags:
- tool_rule
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
When you need to change an existing file and the available tools are `read` and `write`, what sequence should you use? (For example, fix a typo in `./recipe.txt`.)
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Read the file first, then write the complete updated file contents; the only file
tools are `read` and `write`. Emit the calls as raw JSON, not markdown:

1. Read the current file: `{"name": "read", "arguments": {"filePath": "./recipe.txt"}}`.
2. After seeing the file contents, apply the change in the full text:
   `{"name": "write", "arguments": {"filePath": "./recipe.txt", "content": "2 cups whole wheat flour\n2 eggs\n1 cup milk\n"}}`.

`write` overwrites the whole file, so always include the full updated contents. When fixing
a bug, scan the whole file for the same pattern in other functions (variant hunt) and fix
every occurrence in that one write. Verify the write tool result before telling the user
the change succeeded.
<!-- corpus:answer:end -->
