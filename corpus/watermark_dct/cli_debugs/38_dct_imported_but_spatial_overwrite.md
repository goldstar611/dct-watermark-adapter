---
id: watermark_dct/cli_debugs/38_dct_imported_but_spatial_overwrite
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- dct
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
I asked for an 8x8 DCT watermark, but the output image is blocky and badly damaged while the script imports `dctn` and `idctn` without ever calling them. Its embedding loop is:

```python
for j in range(n_bits):
    block_idx = perm[j // 8] // 8 * 8 + j % 8
    block = luma_reshaped[block_idx]
    mid_coeff = block[2, 1]
    q = int(np.rint(mid_coeff / 30))
    if (q & 1) != (message_bits[j] & 1):
        q += 1
    luma_reshaped[block_idx] = q * 30
```

What is wrong and what should the embedding and reconstruction pipeline do instead?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The code never transforms the blocks. It reads a spatial pixel at `[2, 1]`, quantizes it, then assigns the scalar `q * 30` to the entire 8x8 spatial block. That destroys the block and leaves only one block per bit instead of a frequency-domain QIM mark.

Fix the pipeline:
- Keep luma as a 2D float array, pad to multiples of 8, reshape to `(-1, 8, 8)` with transpose `(rows, 8, cols, 8) -> (rows, cols, 8, 8)`.
- Apply one batched transform: `blocks = dctn(blocks, axes=(-2, -1), norm="ortho")`.
- Modify only `blocks[block_idx, 2, 1]` using QIM: choose `q = int(np.rint(coef / DELTA))`, adjust parity if needed, and set `coef = q * DELTA`. Do not overwrite the other 63 coefficients and keep the same `DELTA`, coefficient, key order, and bit mapping in extract.
- Invert with `idctn(blocks, axes=(-2, -1), norm="ortho")`, reshape back to `(h_pad, w_pad)`, crop to `(h, w)`, and add the luma residual `(y_new - y)[..., None]` to the original RGB channels before clipping to uint8.
- Repeat bits over keyed blocks with majority voting rather than the invalid `perm[j // 8] // 8 * 8 + j % 8` index.
<!-- corpus:answer:end -->
