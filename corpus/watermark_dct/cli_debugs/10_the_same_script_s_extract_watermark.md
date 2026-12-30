---
id: watermark_dct/cli_debugs/10_the_same_script_s_extract_watermark
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
The same script's `extract_watermark` was left unchanged: it checks `if block.shape == (8, 8):` and calls `dct_block = np.fft.dct(np.fft.fftshift(block))`, while embed works on RGB blocks via luma. For RGB input `(8, 8, 3)` the shape check is false and extraction returns an empty result; `np.fft.dct` also does not exist. How should extract be made consistent with embed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Extract must mirror embed's exact preprocessing and DCT calls instead of the old
per-channel/grayscale assumptions:

- Load/convert RGB, compute dimensions with `h, w = img.shape[:2]`, and use the same
  weighted luma `y = 0.299*R + 0.587*G + 0.114*B`.
- Build the same 8x8 block view: `y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)`.
- Transform blocks with `dctn(blocks, axes=(-2, -1), norm="ortho")` (never `np.fft.dct`
  or per-channel FFT), read parity at the same `COEF`, and use the same `DELTA`, key,
  `order`, and bit count as embed.
- Majority-vote repeated blocks and decode the length header before reconstructing text.

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn

img = np.asarray(Image.open(args.input).convert("RGB"), dtype=np.uint8)
h, w = img.shape[:2]
y = (0.299 * img[..., 0].astype(np.float64)
     + 0.587 * img[..., 1].astype(np.float64)
     + 0.114 * img[..., 2].astype(np.float64))
blocks = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
dct_blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
# parity = np.rint(dct_blocks[:, COEF[0], COEF[1]] / DELTA).astype(np.int64) & 1
```

Never switch embed and extract to different shapes/APIs; update both, then run
`embed` followed by `extract` on the same image to verify exact output.
<!-- corpus:answer:end -->
