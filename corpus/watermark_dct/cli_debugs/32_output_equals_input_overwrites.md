---
id: watermark_dct/cli_debugs/32_output_equals_input_overwrites
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- file-safety
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark tool accepts the same path for input and output:

```
$ python watermark.py embed --input cover.png --output cover.png --message "secret"
```

It exits 0 and overwrites `cover.png`, so the original input file no longer exists; the
grader reports `input-untouched: FAIL (input file changed)`. Why is this wrong under the
CLI contract, and how should the program handle `--output` equal to `--input`?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The contract requires embed to read the input file and never modify it. When `--output`
resolves to the same file as `--input`, saving the result necessarily destroys the input,
so the program must reject that invocation instead of writing.

Resolve both paths before opening/writing and fail with an error:

```python
import os
import sys

def check_paths(in_path, out_path):
    if os.path.abspath(in_path) == os.path.abspath(out_path):
        raise ValueError("--output must differ from --input")

# in main or embed handler:
try:
    check_paths(args.input, args.output)
except ValueError as exc:
    print(f"error: {exc}", file=sys.stderr)
    sys.exit(1)
```

Only open the input read-only and save to a distinct output path (`Image.open(in_path)`
then `...save(out_path, format="PNG")`). If the paths collide, print the error to stderr,
exit nonzero, and leave the input bytes untouched.
<!-- corpus:answer:end -->
