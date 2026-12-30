---
id: watermark_dct/skills/06_write_a_psnr_function_for_two
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Write a PSNR function for two uint8 images using numpy.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
```python
import numpy as np

def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))
```
<!-- corpus:answer:end -->
