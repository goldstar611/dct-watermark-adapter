---
id: watermark_dct/cli_debugs/29_broad_except_masks_nameerror
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script's `extract` branch wraps everything in:

```python
try:
    extracted_message = extract(image_array, args.key)
    print(extracted_message)
except Exception as e:
    print(f"Error extracting message: {e}")
```

Running `extract` prints `Error extracting message: name 'image_array' is not defined` to stdout and exits with status 0. What is wrong with this error handling, and how should errors be handled for the CLI contract?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The broad `except Exception` hides a programming bug (`NameError` from the wrong variable name), writes the failure to **stdout**, and exits 0. That violates the contract: `extract` stdout must contain only the recovered message, errors must go to stderr, and failures must exit nonzero.

Fix the underlying variable bug (`img_array`, not `image_array`) and do not swallow programming errors:

```python
import sys

if args.command == "extract":
    try:
        message = extract_message(img_array, args.key)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    print(message)   # only exact message on stdout
```

Prefer letting unexpected exceptions propagate (or print to stderr and exit nonzero); catch only expected file/capacity errors, never the whole program with `except Exception: print(...)`. Verify the command exits nonzero and writes nothing to stdout on errors, and prints exactly the message on success.
<!-- corpus:answer:end -->
