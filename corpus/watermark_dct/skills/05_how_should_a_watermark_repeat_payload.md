---
id: watermark_dct/skills/05_how_should_a_watermark_repeat_payload
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
How should a watermark repeat payload bits across many 8x8 blocks and decode them with majority vote, using a key for block ordering?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
```python
import numpy as np

def decode_bits(parity, order, n_bits):
    bits = np.zeros(n_bits, dtype=np.uint8)
    for j in range(n_bits):
        sel = order[j::n_bits]
        bits[j] = 1 if parity[sel].sum() * 2 > len(sel) else 0
    return bits

def block_order(n_blocks, key):
    return np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)
```

Each bit j is written into every block in `order[j::n_bits]`, which spreads it over the
whole image and gives repetition against JPEG/noise.
<!-- corpus:answer:end -->
