---
id: watermark_dct/cli_debugs/16_a_cli_watermark_script_reshapes_the
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script reshapes the luma into `y_blocks = y.reshape(h // 8, 8, w // 8, 8)` and indexes blocks with `row, col = idx // 8, idx % 8; block = y_blocks[row, :, col, :]`. On most images this raises an IndexError or selects the wrong block because the code assumes 8 block-columns. Why is the block indexing wrong and how should blocks be indexed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`idx // 8` and `idx % 8` assume there are always 8 block-columns, but the number of
block columns is `w // 8` (e.g. lenna 248x248 has 31 columns, not 8); the ordered block
index maps to incorrect blocks and embed/extract disagree. Flatten the blocks in a fixed
row-major layout by transposing the 8x8 tiles next to each other:

```python
def to_blocks(y):
    h, w = y.shape
    return y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)

def from_blocks(blocks, h, w):
    return blocks.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)

blocks = to_blocks(y)           # shape (n_blocks, 8, 8), n_blocks = (h // 8) * (w // 8)
# then use blocks[idx] directly with idx from order
```

Use the same `to_blocks` view and `blocks[idx]` indexing in embed and extract; never
recompute `row/col` with a hardcoded 8.
<!-- corpus:answer:end -->
