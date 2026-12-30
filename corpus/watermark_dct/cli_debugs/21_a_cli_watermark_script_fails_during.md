---
id: watermark_dct/cli_debugs/21_a_cli_watermark_script_fails_during
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script fails during embed with:

```
Traceback (most recent call last):
  File "watermark_v8.py", line 52, in embed
    if (q & 1) != int(bits[j]):
TypeError: ufunc 'bitwise_and' not supported for the input types
```

where `q = np.rint(coef / DELTA)`. What is wrong and how should `q` be computed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`np.rint` returns `np.float64`, and bitwise `&` is not supported for floats. Cast the
rounded value to a Python `int` before the parity test and apply the same fix in extract:

```python
import numpy as np

q = int(np.rint(coef / DELTA))
if (q & 1) != int(bits[j]):
    q += 1
coef = q * DELTA

# extract:
bit = int(np.rint(coef / DELTA)) & 1
```

Do not use `np.rint(coef / DELTA) & 1` directly, and avoid `% 2` on float arrays unless
you cast to `int`/`int64` first.
<!-- corpus:answer:end -->
