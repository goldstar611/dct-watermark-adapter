---
id: watermark_dct/cli_debugs/04_a_cli_watermark_program_s_extract
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark program's `extract` command prints `Extracted message: Hello, World` to stdout. The grader reports `extract-exact: FAIL got='Extracted message: Hello, World' want='Hello, World'`. How do you fix this?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`extract` must print the exact recovered message and nothing else on stdout:

```python
def main():
    ...
    if args.cmd == "extract":
        message = extract(args.input, args.key)
        print(message)          # only the message (+ newline)
```

Do not add labels, prompts, debug lines, progress bars or extra prints in extract. Send
diagnostics/errors to stderr via `print(..., file=sys.stderr)` or `raise`, and use exit
status 0 only on success.
<!-- corpus:answer:end -->
