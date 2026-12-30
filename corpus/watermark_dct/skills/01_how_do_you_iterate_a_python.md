---
id: watermark_dct/skills/01_how_do_you_iterate_a_python
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
How do you iterate a Python bytes object to get byte values, and how do you turn a list of ints back into bytes?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Iterating `bytes` yields `int` values 0-255, so do not call `ord()` on them:

```python
vals = list(payload)
assert all(isinstance(v, int) for v in vals)
```

To go back to bytes of a fixed length:

```python
payload = bytes(int(v) & 0xFF for v in vals)[:NBYTES].ljust(NBYTES, b"\x00")
```
<!-- corpus:answer:end -->
