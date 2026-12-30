---
id: watermark_dct/rules/03_how_do_you_choose_delta_for
category: rule
domain: watermark_dct
split: train
tags:
- rule
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
How do you choose DELTA for a watermark task? How is it different for a clean high-PSNR task versus a JPEG/noise robustness task?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Read the prompt for attacks and the required PSNR, then use this table for a 16-byte payload:

```python
# No attack in the prompt (clean / high-invisibility):
if psnr_min >= 44:
    DELTA = 18          # PSNR ~45 dB
elif psnr_min >= 42:
    DELTA = 22          # PSNR ~43 dB
elif psnr_min >= 40:
    DELTA = 28          # PSNR ~41 dB
else:
    DELTA = 30          # PSNR ~40.5 dB

# Robustness required:
# JPEG q90 or Gaussian sigma 1.0  -> DELTA = 28-30 (keep PSNR >= 40 when asked)
# JPEG q70-85 or sigma 1.5-2.0    -> DELTA = 32-36
# JPEG q60-70 or sigma 2.0-3.0    -> DELTA = 36-40 (PSNR drops to ~38-39 dB)
```

Rules of thumb:
- `PSNR ~= 44.0 + 20*log10(24 / DELTA)` on lenna-like function-API modules with a 16-byte
  payload (reference: DELTA 24 -> ~44 dB, 30 -> ~42 dB, 34 -> ~41 dB, 40 -> ~40 dB;
  simpler implementations can be ~1-2 dB lower, so keep margin).
- When the prompt lists NO attack, never use DELTA >= 30 for a PSNR >= 41-42 dB task;
  use DELTA 18-24 and verify (an earlier candidate with DELTA 30 got 40.64 dB and failed 42).
- When an attack is listed AND PSNR >= 40 is required (e.g. sigma 1.0), DELTA 30-32
  gives reference PSNR ~41-42 dB with plenty of margin on BER; DELTA 40 gives ~39.8 dB
  reference (candidate 38.45) and fails PSNR >= 40.
- When the attack is strong (JPEG q60-70, sigma 2.5-3), the PSNR threshold is lower
  (36-38 dB); only then pick DELTA 36-40 (reference ~40-41 dB, but can be lower).
- Verify `psnr(img, out) >= psnr_min` before returning/saving and lower DELTA if it fails.
<!-- corpus:answer:end -->
