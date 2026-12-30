---
id: watermark_dct/cli_debugs/03_the_cli_tool_starts_with_import
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
The CLI tool starts with `import cv2` and fails with `ImportError: module 'cv2' is not allowed in this task`. It uses cv2.imread/cv2.imwrite/cv2.dct. Rewrite the imports and calls using allowed libraries.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Use Pillow for image file I/O and scipy.fft for the 8x8 block DCT:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

img = np.asarray(Image.open(path_in).convert("RGB"), dtype=np.uint8)
# blocks: (n_blocks, 8, 8) view of luma; dctn(blocks, axes=(-2, -1), norm="ortho")
# inverse: idctn(blocks, axes=(-2, -1), norm="ortho")
Image.fromarray(out).save(path_out, format="PNG")
```

Allowed third-party libraries are numpy, scipy and Pillow; cv2/OpenCV, skimage, imageio,
matplotlib and torch are blocked by the grader.
<!-- corpus:answer:end -->
