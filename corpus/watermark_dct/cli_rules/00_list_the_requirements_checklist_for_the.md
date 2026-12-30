---
id: watermark_dct/cli_rules/00_list_the_requirements_checklist_for_the
category: cli_rule
domain: watermark_dct
split: train
tags:
- cli_rule
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
List the requirements checklist for the CLI watermark program: arguments, file handling, output format, invisibility, and extraction.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Required CLI and file flow:

```python
import argparse
import numpy as np
from PIL import Image

# python watermark.py embed --input IN --output OUT --message TEXT [--key INT]
# python watermark.py extract --input IN [--key INT]
img = np.asarray(Image.open(path_in), dtype=np.uint8)   # keep mode/ndim
h, w = img.shape[:2]
h8, w8 = (h // 8) * 8, (w // 8) * 8                     # crop or pad to multiple of 8
# ... 8x8 DCT watermark on luma blocks of the cropped area ...
Image.fromarray(out).save(path_out, format="PNG")       # same width, height, mode
print(extract(path_in, key))   # extract prints only the message
```

- argparse subcommands `embed` / `extract`; `--key` integer default 0.
- Variable UTF-8 messages: 2-byte big-endian length header, `cap = (n_blocks - 16) // 8`,
  pad to cap; at least 12 B at 96x96 and 25 B at 128x160. Derive capacity from shape;
  check `len(raw) > cap` and raise (stderr, nonzero) rather than truncating.
- Luma only, QIM bits in coefficient `(2, 1)`, key-permuted block order, majority vote.
- PSNR: DELTA 24-26 -> ~42-43 dB, 30 -> ~41 dB, 34 -> ~40 dB; verify before saving.
- `extract` prints only the message to stdout; errors to stderr; exit 0 on success.
- Extraction must be complete: embed then extract must round-trip the exact UTF-8 message
  including non-ASCII, quotes, and newlines (print message directly, never
  `json.dumps`/`repr`). Validate header `1 <= n <= cap` and strict UTF-8 decode; raise
  `ValueError("watermark payload is corrupt")` on wrong key/unwatermarked input. Do not
  ship "simplified"/placeholder extraction, do not claim constraints are met while
  conceding it cannot recover the message, and do not offer a proper version later.
- Each print/save line appears once (no duplicated print statements); embed prints at most one line.
- Never modify the input file (reject `--output` equal to `--input`); never use `np.fromfile`
  on PNGs or `np.savez` for output.
- Accept RGB/RGBA/grayscale PNGs: use `h, w = img.shape[:2]`; branch on `ndim` for luma and
  rebuild, preserve original mode (L stays L, RGBA alpha unchanged) and dimensions; never
  unpack `np.array(img).shape` (RGB is `(H, W, 3)`, not 2D). For non-multiple-of-8 sizes,
  crop to `h8/w8` for blocks and paste the modified luma region back; output keeps input
  width/height. Normalizing to `convert("RGB")` is only a fallback that loses mode/alpha.
- DCT API: use `from scipy.fft import dctn, idctn`; numpy has no DCT (`np.fft.dctn`
  raises AttributeError). Use the same `axes=(-2, -1)`, `norm="ortho"` forward/inverse.
- Variant hunt: after finding a failure pattern, scan the whole file for identical/related
  occurrences and fix every one; rerun all affected paths.
- numpy, scipy and Pillow only; cv2, skimage, imageio, matplotlib, torch are blocked.
<!-- corpus:answer:end -->
