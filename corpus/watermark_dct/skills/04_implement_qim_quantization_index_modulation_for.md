---
id: watermark_dct/skills/04_implement_qim_quantization_index_modulation_for
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Implement QIM (quantization index modulation) for embedding and extracting a single bit in a real DCT coefficient with step DELTA.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
```python
import numpy as np

def qim_embed(c, bit, delta):
    c = np.asarray(c, dtype=np.float64)
    t = c / delta
    k = 2.0 * np.round((t - bit) / 2.0) + bit
    return k * delta

def qim_extract(c, delta) -> np.ndarray:
    k = np.rint(np.asarray(c, dtype=np.float64) / delta).astype(np.int64)
    return (k & 1).astype(np.uint8)
```

Embedding sets the coefficient to the nearest value of the lattice with parity `bit`,
so extraction only needs to round `c / delta` and take the parity.
<!-- corpus:answer:end -->
