---
id: watermark_dct/cli_skills/03_a_cli_watermark_tool_must_not
category: cli_skill
domain: watermark_dct
split: train
tags:
- cli_skill
- mode
- dimensions
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark tool must not modify the input file, must handle PNGs that are grayscale (mode L), RGB, or RGBA, and must preserve the input dimensions (including non-multiples of 8). Show the safe loading, geometry, reconstruction, and saving pattern.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Read the input into memory without converting it, crop the working area to multiples of 8,
add the luma residual only to the color channels, and save with the original shape/mode to
a separate output path:

```python
import numpy as np
from PIL import Image

def load(path):
    with Image.open(path) as im:
        return np.asarray(im, dtype=np.uint8).copy()   # L 2D, RGB 3-ch, RGBA 4-ch

def geometry(img):
    h, w = img.shape[:2]
    return (h // 8) * 8, (w // 8) * 8

def luma(a):
    if a.ndim == 2:
        return a.astype(np.float64)
    return 0.299*a[...,0] + 0.587*a[...,1] + 0.114*a[...,2]

def rebuild(a, y_old, y_new):
    out = a.astype(np.float64)
    if a.ndim == 2:
        out += y_new - y_old
    else:
        out[..., :3] += (y_new - y_old)[..., None]   # RGBA alpha stays unchanged
    return out

def save_png(path, arr):
    Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(path, format="PNG")
```

`Image.fromarray` on a 2D array writes mode L, on 3 channels mode RGB, and on 4 channels
mode RGBA; `h8, w8 = geometry(img)` crops only the DCT area and the remaining border pixels
are copied unchanged, so the output has the same width/height and mode as the input. Never
open the input in `"r+b"`/write mode, never overwrite `--input` (reject `--output` equal to
`--input`), and use `format="PNG"` for `.png` output. Converting everything to `"RGB"` loses
grayscale mode and the RGBA alpha channel; if you normalize a channel count, preserve dims
and alpha explicitly.
<!-- corpus:answer:end -->
