---
id: watermark_dct/cli_skills/00_show_how_to_read_an_image
category: cli_skill
domain: watermark_dct
split: valid
tags:
- cli_skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Show how to read an image file (PNG) into a numpy uint8 RGB array and write a numpy RGB array back out as a valid image file using Pillow.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
```python
import numpy as np
from PIL import Image

img = np.asarray(Image.open("input.png").convert("RGB"), dtype=np.uint8)  # (H, W, 3)

Image.fromarray(out.astype(np.uint8)).save("output.png", format="PNG")
```
<!-- corpus:answer:end -->
