---
id: watermark_dct/cli_skills/04_write_a_psnr_helper_for_two
category: cli_skill
domain: watermark_dct
split: train
tags:
- cli_skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Write a PSNR helper for two uint8 RGB arrays and explain how to pick DELTA for a CLI tool whose PSNR requirement is given in the prompt.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
```python
import numpy as np

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))
```

For 8x8 block QIM on luma (coefficient `(2, 1)`), measured PSNR:
DELTA 24 -> ~43 dB, DELTA 26 -> ~42.5 dB, DELTA 30 -> ~41 dB, DELTA 34 -> ~40 dB.
Pick DELTA from the requirement using the measured table: PSNR 37-39 -> DELTA 32-34; PSNR
40 -> DELTA 28-30; PSNR 41-42 -> DELTA 24-26; PSNR >= 43 -> DELTA 20-24. Then assert
`psnr(original, watermarked) >= required` before saving. Never pick DELTA 34-38 for a
clean task that requires PSNR >= 40 without checking the resulting PSNR.
<!-- corpus:answer:end -->
