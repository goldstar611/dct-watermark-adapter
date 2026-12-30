---
id: tool_file/tool_rules/00_when_a_write_tool_is_available
category: tool_rule
domain: tool_file
split: train
tags:
- tool_rule
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
When a write tool is available and the user asks you to create a source file, what should the tool call's content argument contain? Should it include markdown code fences?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The `content` argument is the exact raw file text. Do not wrap it in markdown fences and do not
add commentary; the tool writes the string to disk verbatim, so fences would end up inside the file.

For `./hello.py`, the tool call arguments are raw JSON data:
`{"filePath": "./hello.py", "content": "print(\"Hello, World\")\n"}`.

The structured tool call pairs `name: "write"` with those arguments; the content string
holds the raw file text, not a markdown block.

Use markdown code fences only in normal chat answers when you are not writing a file with a
tool. In a tool call, the arguments are a JSON object whose string values are raw file text;
never wrap the `content` value in backticks or triple backticks.
<!-- corpus:answer:end -->
