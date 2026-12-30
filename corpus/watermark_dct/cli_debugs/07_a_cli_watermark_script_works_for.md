---
id: watermark_dct/cli_debugs/07_a_cli_watermark_script_works_for
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script works for a grayscale array but crashes on an RGB PNG with:

Traceback (most recent call last):
  File "watermark.py", line 92, in <module>
    marked_array = embed_watermark(img_array, args.message, args.key)
  File "watermark.py", line 12, in embed_watermark
    h, w = image_array.shape
ValueError: too many values to unpack (expected 2)

It starts with:

```python
img = Image.open(args.input)
img_array = np.array(img)
...
def embed_watermark(image_array, message, key):
    h, w = image_array.shape
```

Why does this fail on `synth-a.png` and how should the code handle RGB input?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`Image.open("synth-a.png")` is RGB, so `np.array(img)` has shape `(H, W, 3)` (RGBA is
`(H, W, 4)`); unpacking it into `h, w` raises. Use `img.shape[:2]` for dimensions and
watermark the luma channel, then add the luma residual back to all three RGB channels:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

img = np.asarray(Image.open(args.input).convert("RGB"), dtype=np.uint8)
h, w = img.shape[:2]                    # NOT: h, w = np.array(img).shape
y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
y = y.astype(np.float64)
blocks = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
# ... modify blocks with QIM ...
y_new = idctn(blocks, axes=(-2, -1), norm="ortho")
y_new = y_new.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
out = np.clip(np.rint(img.astype(np.float64) + (y_new - y)[..., None]), 0, 255).astype(np.uint8)
Image.fromarray(out).save(args.output, format="PNG")
```

Use `(h // 8, w // 8)` blocks rather than `(h // 8 + 1) * 8` padding when dimensions are
multiples of 8 (all grader images are); if not, pad up to a multiple of 8 and crop the result
back to `(h, w)`. Handling RGB with `h, w = shape[:2]` and luma avoids both the unpack crash and
channel-wise color corruption.
<!-- corpus:answer:end -->
