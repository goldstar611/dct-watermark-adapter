---
id: watermark_dct/cli_debugs/11_the_patched_embed_computes_block_8x8
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
The patched embed computes `block_8x8 = block.reshape(8, 8, 3).mean(axis=2)` and writes `block_8x8.reshape(8, 8, 3)` back into all three channels. Why does this corrupt color and what should replace it?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Channel mean is not luma (it ignores the 0.299/0.587/0.114 perceptual weights), and
writing the same gray block back to R, G, and B destroys the chroma channels, turning
the color image gray/desaturated. Use weighted luma for the DCT blocks and add only the
luma residual back to the original RGB image:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

img = np.asarray(Image.open(args.input).convert("RGB"), dtype=np.uint8)
h, w = img.shape[:2]
y = (0.299 * img[..., 0].astype(np.float64)
     + 0.587 * img[..., 1].astype(np.float64)
     + 0.114 * img[..., 2].astype(np.float64))
blocks = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)

# embed: dctn(blocks, axes=(-2, -1), norm="ortho"); modify QIM bits ...
y_new = idctn(blocks, axes=(-2, -1), norm="ortho")
y_new = y_new.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
out = np.clip(np.rint(img.astype(np.float64) + (y_new - y)[..., None]), 0, 255).astype(np.uint8)
Image.fromarray(out).save(args.output, format="PNG")
```

Because only `(y_new - y)` is added to every channel, R/G/B differences (color) are
preserved while PSNR stays high.
<!-- corpus:answer:end -->
