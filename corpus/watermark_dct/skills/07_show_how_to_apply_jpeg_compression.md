---
id: watermark_dct/skills/07_show_how_to_apply_jpeg_compression
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Show how to apply JPEG compression (PIL) and additive Gaussian noise attacks to a uint8 RGB array for testing watermark robustness.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
```python
import io
import numpy as np
from PIL import Image

def jpeg_attack(img, quality):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

def noise_attack(img, sigma, seed=0):
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
```
<!-- corpus:answer:end -->
