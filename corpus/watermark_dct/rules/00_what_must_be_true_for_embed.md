---
id: watermark_dct/rules/00_what_must_be_true_for_embed
category: rule
domain: watermark_dct
split: train
tags:
- rule
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
What must be true for embed(img, payload, key) to pass an invisibility check of PSNR >= 38 dB and exact clean extraction with a 16-byte payload?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Core requirements for a 16-byte clean 8x8-DCT watermark module:

```python
import numpy as np
from scipy.fft import dctn, idctn

DELTA = 28
PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8
COEF = (2, 1)

# embed: luma -> 8x8 blocks -> dctn(blocks, axes=(-2, -1), norm="ortho")
#   -> QIM bits in COEF with DELTA -> idctn -> rebuild RGB -> uint8
# extract: same blocks -> parity = np.rint(coeff / DELTA) & 1
#   -> majority over order[j::N_BITS] -> np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
```

- Luma only, mid-frequency coefficient `(2, 1)` (never DC), `DELTA` <= ~38.
- Repeat each of the 128 bits over key-permuted blocks `order[j::N_BITS]`; majority vote.
- Rebuild RGB: `np.clip(np.rint(img + (y_new - y)[..., None]), 0, 255).astype(np.uint8)`.
- Return `bytes` from extract; embed/extract stay stateless across processes; PSNR >= 38 dB.
<!-- corpus:answer:end -->
