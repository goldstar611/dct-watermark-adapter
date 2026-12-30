---
id: watermark_dct/cli_debugs/13_a_cli_watermark_script_imports_only
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script imports only `numpy as np` and `PIL.Image`, then crashes on embed with:

```
Traceback (most recent call last):
  File "watermark_v7.py", line 136, in <module>
    embed_message(args.input, args.output, args.message, args.key)
  File "watermark_v7.py", line 49, in embed_message
    block_dct = np.fft.dctn(block[:, :, k])
AttributeError: module 'numpy.fft' has no attribute 'dctn'
```

It also calls `np.fft.idctn` in embed and extract. What is wrong with the API calls and how should the script use DCT correctly?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`numpy.fft` has no 2D DCT functions (`dct`, `dctn`, `idctn` are not in numpy). The 2D
block DCT APIs live in `scipy.fft`:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

img = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.uint8)
h, w = img.shape[:2]
y = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float64)
blocks = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)

# embed: forward DCT, modify QIM bits in coefficient (2, 1), then inverse
dct_blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
# ... quantize/extract bits with key + repetition ...
y_new = idctn(dct_blocks, axes=(-2, -1), norm="ortho")
y_new = y_new.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
out = np.clip(np.rint(img.astype(np.float64) + (y_new - y)[..., None]), 0, 255).astype(np.uint8)
Image.fromarray(out).save(out_path, format="PNG")

# extract uses the SAME forward call, never idctn:
# dct_blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
```

Do not run DCT per RGB channel or unpack RGB as `(h, w)`: convert to luma first, transform
`axes=(-2, -1)` with `norm="ortho"`, and use `idctn` only to reconstruct the image. Update
both embed and extract, add the scipy import, and execute the CLI to verify.
<!-- corpus:answer:end -->
