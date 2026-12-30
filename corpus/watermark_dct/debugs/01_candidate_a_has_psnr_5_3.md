---
id: watermark_dct/debugs/01_candidate_a_has_psnr_5_3
category: debug
domain: watermark_dct
split: valid
tags:
- debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Candidate A has PSNR 5.3 dB and extract BER 0.52. It embeds payload bytes into the DC coefficient like this:

```python
dct_block[0, 0] = payload_int[byte_idx]
t = 2 * round((c / delta - bit) / 2) + bit
```

Why does it fail and what is the fix?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Writing bytes into the DC coefficient changes block brightness (PSNR collapse, 5-30 dB)
and the byte value is not recoverable after IDCT -> uint8 -> DCT. Also the QIM lattice
must use the same DELTA on both sides and only one bit per coefficient.

Fix: use a mid-frequency coefficient `(2, 1)` with QIM bit embedding, `DELTA` ~30, spread
each bit across `order[j::N_BITS]` blocks, majority vote in extract, and convert payload
with `np.unpackbits(np.frombuffer(payload, dtype=np.uint8))` / `np.packbits(...).tobytes()`.

Key parts:

```python
COEF = (2, 1)
DELTA = 30
# embed: per block, t = c / DELTA; k = 2*np.round((t - bit)/2) + bit; c = k * DELTA
# extract: bit = int(np.rint(c / DELTA)) & 1, then majority over order[j::N_BITS]
```
<!-- corpus:answer:end -->
