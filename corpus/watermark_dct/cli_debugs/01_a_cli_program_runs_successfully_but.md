---
id: watermark_dct/cli_debugs/01_a_cli_program_runs_successfully_but
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI program runs successfully but `PIL.Image.open(output_path)` fails: the output file is not a valid image. The script ends with:

```python
np.savez_compressed(output_path, data=out)
```

It was invoked as `python watermark.py embed --input in.png --output out.png --message hi`. Fix the output step and state which format to use.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`np.savez_compressed` writes an `.npz` numpy archive (raw bytes, not pixels) even if the path
ends in `.png`. Decode/encode pixels with Pillow:

```python
import numpy as np
from PIL import Image

out = np.clip(np.rint(out), 0, 255).astype(np.uint8)  # (H, W, 3) RGB
Image.fromarray(out).save(output_path, format="PNG")
```

The output must be a real image file (PNG for `.png`), with the same width and height as the
input. Do not use `np.save`/`np.savez` or write raw pixel bytes with `tofile` for the output
image path.
<!-- corpus:answer:end -->
