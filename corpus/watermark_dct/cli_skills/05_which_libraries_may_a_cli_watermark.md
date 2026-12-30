---
id: watermark_dct/cli_skills/05_which_libraries_may_a_cli_watermark
category: cli_skill
domain: watermark_dct
split: train
tags:
- cli_skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Which libraries may a CLI watermark program import, and how do you do file I/O and DCT with them?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Allowed: numpy, scipy (`scipy.fft.dctn`, `scipy.fft.idctn`), and Pillow (`PIL.Image`).
Blocked: cv2/OpenCV, skimage, imageio, matplotlib, torch.

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

img = np.asarray(Image.open(path_in).convert("RGB"), dtype=np.uint8)
# 8x8 block DCT: dctn(blocks, axes=(-2, -1), norm="ortho"), inverse with idctn(...)
Image.fromarray(out).save(path_out, format="PNG")
```

Do not use `np.fromfile` on PNG files: it returns raw compressed bytes, not pixels.
<!-- corpus:answer:end -->
