---
id: watermark_dct/skills/14_how_do_you_watermark_an_image_whose
category: skill
domain: watermark_dct
split: train
tags:
- skill
- crop
- image-size
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
How do you watermark an image whose height or width is not a multiple of 8 without a reshape error, and how do you keep the bordering pixels unchanged?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Round the dimensions down to the largest multiple of 8, build blocks only from that
top-left region, and paste the modified luma back into a copy of the original-luma array so
the border keeps its original value:

```python
import numpy as np
from scipy.fft import dctn, idctn

DELTA = 28
PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8
COEF = (2, 1)

def _luma(img):
    return (
        0.299 * img[..., 0].astype(np.float64)
        + 0.587 * img[..., 1].astype(np.float64)
        + 0.114 * img[..., 2].astype(np.float64)
    )

def crop_blocks(y):
    h, w = y.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    if h8 == 0 or w8 == 0:
        raise ValueError("image smaller than one 8x8 block")
    b = y[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    return b, h8, w8

def uncrop_blocks(b, h8, w8):
    y = idctn(b, axes=(-2, -1), norm="ortho")
    return y.reshape(h8 // 8, w8 // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h8, w8)

def embed(img, payload, key):
    img = np.asarray(img)
    y = _luma(img)
    blocks, h8, w8 = crop_blocks(y)
    if N_BITS > blocks.shape[0]:
        raise ValueError("not enough 8x8 blocks for payload")
    d = dctn(blocks, axes=(-2, -1), norm="ortho")
    bits = np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))
    order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(d.shape[0])
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        t = d[sel, COEF[0], COEF[1]] / DELTA
        k = 2.0 * np.round((t - bits[j]) / 2.0) + bits[j]
        d[sel, COEF[0], COEF[1]] = k * DELTA
    y_new = y.astype(np.float64).copy()
    y_new[:h8, :w8] = uncrop_blocks(d, h8, w8)
    out = img.astype(np.float64) + (y_new - y)[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)

def extract(img, key):
    img = np.asarray(img)
    blocks, h8, w8 = crop_blocks(_luma(img))
    d = dctn(blocks, axes=(-2, -1), norm="ortho")
    order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(d.shape[0])
    parity = np.rint(d[:, COEF[0], COEF[1]] / DELTA).astype(np.int64) & 1
    bits = np.zeros(N_BITS, dtype=np.uint8)
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        bits[j] = 1 if parity[sel].sum() * 2 > len(sel) else 0
    return np.packbits(bits).tobytes()
```

Extraction must apply the same `crop_blocks` to the decoded image so the block count,
keyed permutation, and `order[j::N_BITS]` groups match embed exactly. Never call
`reshape(h // 8, 8, ...)` on the uncropped array: the remainder rows/columns make the
reshape fail, and padding creates fake blocks that are not in the original image.
<!-- corpus:answer:end -->
