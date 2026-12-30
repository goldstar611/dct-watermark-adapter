---
id: watermark_dct/cli_debugs/25_after_passing_key_7_the_same
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
After passing `--key 7`, the same CLI script fails during extraction:

```
Traceback (most recent call last):
  File "watermark_v7.py", line 67, in extract_message
    if dct_block[0, 0].real > 1:
ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()
```

It opens an RGB PNG with `img_array = np.array(img)`, takes `block = img_array[i:i+8, j:j+8]`, and runs `dct_block = np.fft.fft2(block)`. Why is this an array, and how should the transform/extraction be fixed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`Image.open(...)` on an RGB PNG produces `img_array` of shape `(H, W, 3)`, so each
`block` is `(8, 8, 3)`. `np.fft.fft2(block)` transforms the last two axes and leaves the
three channels intact, making `dct_block[0, 0]` a 3-element array; comparing that array
with `> 1` in an `if` raises the ambiguous-truth `ValueError`. Also:

- `np.fft.fft2` is an FFT, not the required 8x8 block DCT (`scipy.fft.dctn`/`idctn`).
- Embedding constants in DC/AC coefficients does not encode message bits or a length
  header, and there is no keyed repetition/majority decoding.
- Extract prints a prefix instead of only the recovered message.

Fix by converting RGB to a 2D weighted luma channel, operating on 8x8 luma blocks with
scipy DCT, and using QIM bit decoding:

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
blocks = dctn(blocks, axes=(-2, -1), norm="ortho")   # 2D luma blocks; no channel axis
# extract bit from QIM parity at (2, 1), not a raw DC threshold:
bit = int(np.rint(blocks[idx, 2, 1] / DELTA)) & 1
```

Embed real UTF-8 payload bits with a 2-byte length header and keyed repetition, write
the luma residual back to the original RGB image, and print only the decoded message.
<!-- corpus:answer:end -->
