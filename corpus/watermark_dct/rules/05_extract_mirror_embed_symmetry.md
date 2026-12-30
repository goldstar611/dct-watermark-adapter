---
id: watermark_dct/rules/05_extract_mirror_embed_symmetry
category: rule
domain: watermark_dct
split: train
tags:
- rule
- symmetry
- indexing
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
What must stay identical between embed and extract in a keyed repeated-bit DCT watermark, and why does an indexing mismatch produce garbage or UnicodeDecodeError?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Extraction is the mirror of embedding; every transformation and index rule must match on
both sides:

- Same 2D luma conversion (`0.299 R + 0.587 G + 0.114 B` on the first 3 channels).
- Same crop/block reshape and same DCT/IDCT calls: `dctn/idctn(..., axes=(-2, -1),
  norm="ortho")`.
- Same coefficient coordinate `COEF`, same `DELTA`, and same QIM parity convention
  (`np.rint(coef / DELTA) & 1` after casting to int).
- Same bit count `N_BITS` derived identically from the image shape (fixed
  `PAYLOAD_BYTES * 8` for the function API; `2-byte header + cap` for the variable CLI
  contract, with `cap = (n_blocks - 16) // 8`).
- Same keyed block order from `np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)`
  and the same repetition pattern `order[j::N_BITS]`:

```python
import numpy as np

def bit_sets(n_blocks, key, n_bits):
    order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)
    return [order[j::n_bits] for j in range(n_bits)]

# embed: for j, sel in enumerate(bit_sets(...)): write bits[j] into COEF of blocks[sel]
# extract: for j, sel in enumerate(bit_sets(...)):
#     bits[j] = 1 if parity[sel].sum() * 2 > len(sel) else 0   # majority, tie -> 0
```

If embed writes raw `blocks[idx]` while extract reads `blocks[order[idx]]` (or the two
sides use different `n_bits`, different `N_BITS`, different crop, or different majority
tie-breaking), the votes come from unrelated blocks, bits decode at random, and a 2-byte
header can turn into a huge length and `UnicodeDecodeError`. Keep one shared helper and
call it from both embed and extract; never compute the order or bit count separately.
<!-- corpus:answer:end -->
