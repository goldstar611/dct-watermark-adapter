---
id: watermark_dct/cli_debugs/05_a_cli_watermark_script_produces_output
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script produces output visibly corrupted with a strong red hue: PSNR is only ~8 dB and the RGB means are badly shifted. It contains:

```python
from scipy.fftpack import dctn
img_float = np.array(Image.open(in_path)).astype(np.float32)
dct_image = dctn(img_float, norm='ortho')          # forward, default axes
dct_image[0, 0] += bit / 255                       # embed bits in DC only
modified = dctn(dct_image, norm='ortho', axes=(0, 1))  # wrong inverse
Image.fromarray(np.clip(modified, 0, 255).astype(np.uint8)).save(out_path)
```

Why is the image ruined and how do you fix it?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Three bugs combine to destroy the pixels:
1. `dctn(img_float, norm="ortho")` with no `axes` transforms only the last axis (1D along width),
   while the second call transforms `axes=(0, 1)` (2D) and uses `dctn` instead of `idctn`. The
   result is not an inverse transform: values blow up and clip, shifting channel means (red cast,
   PSNR ~6-9 dB).
2. The image is RGB, not 8x8 blocks, and the message is added to a single DC value instead of
   QIM bits in a mid-frequency coefficient.
3. There is no extract function and the message is not packed with a length header.

Fix with Pillow + scipy.fft, luma-only 8x8 blocks, `idctn` on the SAME axes, QIM + repetition:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

DELTA = 30
COEF = (2, 1)

img = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.uint8)
h, w = img.shape[:2]
y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
y = y.astype(np.float64)
blocks = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
# ... QIM embed bits in blocks[:, COEF[0], COEF[1]] with DELTA order[j::n_bits] ...
y_new = idctn(blocks, axes=(-2, -1), norm="ortho")
y_new = y_new.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
out = np.clip(np.rint(img.astype(np.float64) + (y_new - y)[..., None]), 0, 255).astype(np.uint8)
Image.fromarray(out).save(out_path, format="PNG")
```

Forward and inverse must use the same `dctn`/`idctn(..., axes=(-2, -1), norm="ortho")` pair and
only the luma residual `(y_new - y)` is added back, so colors stay intact and PSNR stays ~41 dB.
<!-- corpus:answer:end -->
