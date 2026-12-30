---
id: watermark_dct/skills/03_given_an_rgb_uint8_image_and
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Given an RGB uint8 image and a modified luma channel y_new, show how to rebuild the RGB image without color drift, and how to compute luma.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
```python
import numpy as np

def luma(img):
    return (
        0.299 * img[..., 0].astype(np.float64)
        + 0.587 * img[..., 1].astype(np.float64)
        + 0.114 * img[..., 2].astype(np.float64)
    )

def with_luma(img, y_old, y_new):
    out = img.astype(np.float64) + (y_new - y_old)[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
```
<!-- corpus:answer:end -->
