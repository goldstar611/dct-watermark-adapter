---
id: watermark_dct/cli_debugs/20_a_corrected_cli_watermark_script_still
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A corrected CLI watermark script still has PSNR only ~11.8 dB. Its QIM code is:

```python
q = np.rint(coef / 30)
if bit == 1:
    q = np.clip(q, 0, 1)
else:
    q = np.clip(q, 0, 1)
dct_block[2, 1] = (q + 1) * 30 if bit == 0 else q * 30
```

Why does this wreck PSNR and decode the wrong bit, and what is the correct QIM update?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Clipping `q` to `0..1` forces every coefficient in `(2, 1)` to only 0, 30, or 60,
which is a huge luma distortion (PSNR ~11.8 dB). The mapping is also inverted/inconsistent:
`bit == 0` gets `(q + 1) * 30` while `bit == 1` gets `q * 30`, so parity does not match
the bit and extract's parity rule fails.

Adjust only the parity of the nearest quantization level; never clip `q`:

```python
import numpy as np

DELTA = 30
q = int(np.rint(dct_block[2, 1] / DELTA))   # nearest DELTA level
if (q & 1) != int(bit):
    q += 1                                  # flip parity by moving one level
dct_block[2, 1] = q * DELTA

# extract: bit = int(np.rint(coef / DELTA)) & 1
```

Keep `q` as a full integer level (can be negative or large), use the same `DELTA`,
`COEF = (2, 1)`, key, and repetition in embed and extract, and add only the luma
residual back to the original RGB image.
<!-- corpus:answer:end -->
