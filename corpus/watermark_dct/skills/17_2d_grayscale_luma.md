---
id: watermark_dct/skills/17_2d_grayscale_luma
category: skill
domain: watermark_dct
split: train
tags:
- skill
- grayscale
- luma
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
How do you compute luma and rebuild the image when the input may be 2D grayscale (H, W) with luma in channel 0, or RGB/RGBA, without assuming three channels exist?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Branch on dimensionality instead of indexing `img[..., 1]` unconditionally:

```python
import numpy as np

def luma(img):
    a = np.asarray(img)
    if a.ndim == 2:
        return a.astype(np.float64)
    if a.shape[2] == 1:
        return a[..., 0].astype(np.float64)
    return (
        0.299 * a[..., 0].astype(np.float64)
        + 0.587 * a[..., 1].astype(np.float64)
        + 0.114 * a[..., 2].astype(np.float64)
    )

def rebuild(img, y_old, y_new):
    a = np.asarray(img)
    diff = y_new - y_old
    if a.ndim == 2:
        out = a.astype(np.float64) + diff
    elif a.shape[2] == 1:
        out = a.astype(np.float64) + diff[..., None]
    else:
        out = a.astype(np.float64)
        out[..., :3] += diff[..., None]   # keep alpha channel unchanged for RGBA
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
```

For 2D grayscale the single channel is the luma itself (no weighted sum), and the residual
is added without a trailing channel axis. For a CLI tool, keep the loaded array shape: a
mode-L PNG loads as `(H, W)` 2D, RGB as `(H, W, 3)`, and RGBA as `(H, W, 4)` with alpha left
untouched; rebuild and save the same shape/mode so grayscale output stays mode L and RGBA
keeps alpha (`Image.fromarray` on 2D/3-channel/4-channel arrays selects L/RGB/RGBA). If you
normalize to `convert("RGB")` as a fallback, remember that output becomes RGB PNG and loses
the original grayscale mode and alpha channel. On non-multiple-of-8 sizes, crop the luma to
multiples of 8, embed there, and paste the modified luma back into a copy of the full luma
so the border and output dimensions are preserved.
<!-- corpus:answer:end -->
