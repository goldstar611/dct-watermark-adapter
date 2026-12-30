---
id: watermark_dct/rules/02_list_the_exact_scipy_and_numpy
category: rule
domain: watermark_dct
split: train
tags:
- rule
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
List the exact scipy and numpy calls for an 8x8 block DCT watermark module and the common wrong calls to avoid.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Use these exact calls:

```python
import numpy as np
from scipy.fft import dctn, idctn

blocks = dctn(blocks, axes=(-2, -1), norm="ortho")   # 8x8 block DCT
blocks = idctn(blocks, axes=(-2, -1), norm="ortho")  # inverse DCT
bits = np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))
payload = np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
out = np.clip(np.rint(x), 0, 255).astype(np.uint8)
```

Avoid: `np.fft.dct`, `np.fft.dct2`, `scipy.fftpack.dct2`, `scipy.fftpack.idct2`,
`ord(c)` on bytes, returning `str`, and using `(0, 0)` as the embedding coefficient.
<!-- corpus:answer:end -->
