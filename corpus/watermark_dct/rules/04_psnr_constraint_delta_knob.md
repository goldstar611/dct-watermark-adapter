---
id: watermark_dct/rules/04_psnr_constraint_delta_knob
category: rule
domain: watermark_dct
split: train
tags:
- rule
- psnr
- delta
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A DCT watermark task gives a PSNR floor and an attack/BER requirement. Which parameter is the constraint and which is the tuning knob, and what should you change in which direction when extraction or PSNR fails?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`PSNR(original, watermarked) >= psnr_min` is a hard constraint; `DELTA` (the QIM step on a
mid-band coefficient such as `(2, 1)`) is the tuning knob.

Reference measurements on ~248x248 lenna, 16-byte payload, coefficient `(2, 1)`:
DELTA 16 -> ~46.6 dB, 18 -> ~45.8 dB, 20 -> ~44.7 dB, 24 -> ~43.1 dB, 28 -> ~41.8 dB,
30 -> ~41.0 dB, 34 -> ~40.0 dB, 38 -> ~39.0 dB, 40 -> ~38.5 dB (varies ~0.3 dB with the
random payload/key; less careful implementations can sit 1-2 dB lower).

Directional diagnostics:
- PSNR is below the floor -> lower DELTA (e.g. 34 -> 28 -> 24) and measure again; do not
  lower the payload or touch the DC coefficient.
- Extract BER is too high after JPEG/noise -> raise DELTA while staying above the PSNR
  floor; larger DELTA widens the quantization margin against the attack.
- Both fail at once -> you have no legal DELTA; increase repetition (spread each bit over
  more key-permuted blocks via `order[j::N_BITS]`, or use a second mid-band coefficient
  per block when the PSNR budget allows it) and re-measure both metrics.
- Clean task (no attack listed) -> pick the smallest DELTA that round-trips exactly
  (often 16-24); a robust DELTA (34+) wastes PSNR and fails high-PSNR checks.

Always verify instead of trusting the estimate:

```python
import numpy as np

def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(255.0 * 255.0 / mse))

# candidate DELTA chosen from the table
assert psnr(img, out) >= psnr_min
# if it fails: DECREASE delta and re-measure; if attack BER is high: INCREASE delta
# within the PSNR budget (or add repetition) and re-check both.
```
<!-- corpus:answer:end -->
