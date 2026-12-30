---
id: watermark_dct/skills/02_show_the_correct_scipy_calls_to
category: skill
domain: watermark_dct
split: valid
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Show the correct scipy calls to compute and invert an 8x8 block DCT over a 2D float image, and say which APIs are wrong.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Use `scipy.fft.dctn` / `scipy.fft.idctn` with `axes=(-2, -1)` and `norm="ortho"`:

```python
import numpy as np
from scipy.fft import dctn, idctn

def to_blocks(a):
    h, w = a.shape
    return a.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)

def from_blocks(b, h, w):
    return b.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)

blocks = dctn(to_blocks(a.astype(np.float64)), axes=(-2, -1), norm="ortho")
a2 = from_blocks(idctn(blocks, axes=(-2, -1), norm="ortho"), a.shape[0], a.shape[1])
```

Wrong: `np.fft.dct`, `np.fft.dct2`, `scipy.fftpack.dct2`, `scipy.fftpack.idct2` (they do not exist),
and calling `dctn` without `axes=(-2, -1)` (only transforms the last axis).
<!-- corpus:answer:end -->
