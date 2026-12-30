---
id: watermark_dct/cli_debugs/17_a_cli_watermark_script_embeds_each
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script embeds each bit with `dct_block[2, 1] += 30 if bit else -30` and extracts with `round(coef / 30) % 2 == 1`. Clean extraction is unreliable and attacks make it worse. Why is this not valid QIM, and how should embed/extract encode a bit?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Adding `±30` without quantizing does not place the coefficient on a parity lattice:
the starting coefficient can have either parity, repeated edits drift, and extract's
`round(c/30) % 2` can return the wrong bit. Use true QIM on a fixed `DELTA` and
`COEF = (2, 1)` in both functions:

```python
import numpy as np

DELTA = 30
COEF = (2, 1)

# embed bit (from np.unpackbits) into every block in order[j::n_bits]:
q = int(np.rint(blocks[idx, COEF[0], COEF[1]] / DELTA))
if (q & 1) != int(bit):
    q += 1                     # move one level so parity matches the bit
blocks[idx, COEF[0], COEF[1]] = q * DELTA

# extract: parity of the nearest DELTA level
bit = int(np.rint(blocks[idx, COEF[0], COEF[1]] / DELTA)) & 1
```

Spread each bit over key-permuted blocks `order[j::n_bits]` and majority-vote in extract
so JPEG/noise errors are averaged out; use the same `DELTA`, `COEF`, `n_bits`, and `order`
in embed and extract.
<!-- corpus:answer:end -->
