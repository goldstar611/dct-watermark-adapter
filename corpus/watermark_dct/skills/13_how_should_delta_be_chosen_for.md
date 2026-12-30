---
id: watermark_dct/skills/13_how_should_delta_be_chosen_for
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
How should DELTA be chosen for an 8x8 block DCT QIM watermark task? Walk through the choices from high invisibility to high robustness and explain what each costs or buys.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
DELTA is the QIM step size on a DCT coefficient. It trades invisibility against robustness:
- Increasing DELTA raises the quantisation margin (~DELTA/2 before a coefficient can cross to the
  wrong parity) but adds distortion. PSNR falls ~6 dB each time DELTA doubles:
  `PSNR ~= PSNR_ref + 20*log10(DELTA_ref / DELTA)`.
- Measured on ~248x248 lenna with a 16-byte payload and a mid-band coefficient (2, 1), QIM bits
  repeated across `order[j::N_BITS]` blocks (reference module):
  DELTA 18 -> ~46.6 dB, 22 -> ~44.8 dB, 24 -> ~44.3 dB, 26 -> ~43.6 dB, 28 -> ~43.0 dB,
  30 -> ~42.3 dB, 34 -> ~41.2 dB, 38 -> ~40.3 dB, 40 -> ~39.8 dB.
  Simpler/less careful implementations can be ~1-2 dB lower, so always keep margin.
- Perturbations that must fit inside that margin: uint8 rounding + IDCT round-trip (small, ~1),
  JPEG compression, additive Gaussian noise (sigma), and clipping at 0/255 (worse at large DELTA).
- Repetition helps: each bit is written into every block of `order[j::N_BITS]` and extract
  majority-votes. Lenna 16 B = 128 bits over ~961 blocks gives ~7.5 repetitions; a 96x96 image
  has only 144 blocks (~1 repetition for 16 B), and 24-40 byte payloads also have fewer
  repetitions, so small images / large payloads need the upper end of each DELTA range.

Choose DELTA from the prompt (attacks listed + PSNR threshold):

```python
import numpy as np

# Clean task (no attack in the prompt): use low DELTA, just enough round-trip margin.
if psnr_min >= 44:
    DELTA = 18          # ~45 dB
elif psnr_min >= 42:
    DELTA = 22          # ~43-44 dB
elif psnr_min >= 40:
    DELTA = 28          # ~41 dB
else:
    DELTA = 30          # ~41 dB; e.g. clean PSNR >= 38-39 or large payloads

# Robustness required:
# JPEG q90 or Gaussian sigma 1.0, PSNR >= 40  -> DELTA = 30 (reference ~42.3 dB, keep margin)
# JPEG q70-85 or Gaussian sigma 1.5-2.0      -> DELTA = 32-36 (~41 dB)
# JPEG q60-70 or Gaussian sigma 2.0-3.0      -> DELTA = 36-40 (~40-41 dB; thresholds are lower)
```

Why each choice:
- DELTA 16-18: near-maximum invisibility (~46-47 dB reference), only safe for clean tasks with
  generous PSNR (>=44); any real attack or large payload will cause bit errors.
- DELTA 20-24: clean tasks requiring PSNR >= 41-43; reference ~44-46 dB gives plenty of margin for
  IDCT/uint8 rounding and clean extraction, but still too fragile for JPEG/noise.
- DELTA 28-30: clean tasks with lower PSNR floors and mild attacks. DELTA 30 is the sweet spot for
  sigma 1.0 noise with PSNR >= 40: reference ~42.3 dB and majority-vote BER ~0 after noise.
- DELTA 32-36: moderate attacks (JPEG q70-85, sigma 1.5-2); reference ~41 dB, so only use when the
  threshold is <= 40 (or ~39 with margin).
- DELTA 36-40: strong attacks (JPEG q60-70, sigma 2-3); reference ~40-41 dB but simpler
  implementations can fall to ~38-39, so use only when the threshold is <= 38-39. Never use DELTA
  34-40 for a clean task needing PSNR >= 40 (reference DELTA 40 is ~39.8 dB and a candidate can
  land lower); keep DELTA 18-28 and verify. DELTA 40 with sigma 1.0 and PSNR >= 40 fails
  invisibility (~39.8 dB reference; an earlier candidate got 38.45) even though the noise attack
  passes.

Always verify before returning: compute `psnr(original, out)` and compare with `psnr_min`; if it
is short, lower DELTA (e.g. 40 -> 30 for sigma 1.0 + PSNR >= 40) and re-check. Never use the DC
coefficient or whole-image DCT; keep COEF = (2, 1) and the key-permuted repetition scheme.
<!-- corpus:answer:end -->
