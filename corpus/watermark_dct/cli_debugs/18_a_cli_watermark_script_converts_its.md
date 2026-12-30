---
id: watermark_dct/cli_debugs/18_a_cli_watermark_script_converts_its
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script converts its input with `Image.open(path).convert('L')` and rebuilds output RGB by scaling luma into R/G/B, producing PSNR ~8 dB and badly shifted RGB channel means. Why does this fail and how should the output image be reconstructed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`convert('L')` throws away color, and scaling luma into three channels corrupts the
image (PSNR ~8 dB and channel means drift). Load RGB, compute weighted luma only for the
DCT blocks, and add the luma residual back to the original RGB image so chroma is
preserved:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

img = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.uint8)
h, w = img.shape[:2]
y = (0.299 * img[..., 0].astype(np.float64)
     + 0.587 * img[..., 1].astype(np.float64)
     + 0.114 * img[..., 2].astype(np.float64))
blocks = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
# ... modify blocks ...
y_new = idctn(blocks, axes=(-2, -1), norm="ortho")
y_new = y_new.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
out = np.clip(np.rint(img.astype(np.float64) + (y_new - y)[..., None]), 0, 255).astype(np.uint8)
Image.fromarray(out).save(out_path, format="PNG")
```

Add only `(y_new - y)` broadcast to all channels; never replace R/G/B with a single
scaled luma channel.
<!-- corpus:answer:end -->
