---
id: watermark_dct/cli_debugs/12_user_asks_fix_the_valueerror_in
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
User asks: "Fix the ValueError in this Python file." The assistant fixes line 12 in `parse_user()` but leaves the exact same code in `parse_item()` a few lines below:

```python
def parse_user(line):
    parts = line.split(",")
    name, age = parts          # line 12: ValueError: too many values to unpack
    return name, age

def parse_item(line):
    parts = line.split(",")
    name, price = parts        # same bug remains here
    return name, price
```

The user reports the error again after the first edit. What process should the assistant use, and what needs to change?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
This is a **variant hunt**: after finding a bug pattern, search the whole file for the
same or nearly identical construct before editing, then fix every occurrence (and check
imports/other functions that share the pattern). Do not stop after the first matching
line; re-read the file and re-run the reproducer after editing.

For example, safely validate/split both functions consistently instead of fixing only the
first unpack:

```python
def _split_two(line):
    parts = line.split(",")
    if len(parts) != 2:
        raise ValueError(f"expected 2 fields, got {len(parts)}: {line!r}")
    return parts

def parse_user(line):
    name, age = _split_two(line)
    return name, age

def parse_item(line):
    name, price = _split_two(line)
    return name, price
```

Steps: `read` the whole file, scan for repeated patterns such as `line.split(",")` /
2-variable unpacking, update both functions in one complete `write`, then run the code on
inputs covering both paths.
<!-- corpus:answer:end -->
