---
id: watermark_dct/cli_debugs/00_this_cli_script_crashes_on_a
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
This CLI script crashes on a PNG input with:

Traceback (most recent call last):
  File "watermark.py", line 26, in embed_message
    img_float[0, 0] += int(bits[0]) / 255
IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed

It starts with:

```python
img = np.array(np.fromfile(image_path, dtype=np.uint8))
img_float = img.astype(np.float32)
# ... modifies img_float[0, 0] ...
np.savez_compressed(output_path, data=img_float)
```

What is wrong and what needs to change?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`np.fromfile` on a PNG reads the raw compressed file bytes (signature + chunks) as a 1D
array, not decoded pixels; it also saves an `.npz` archive instead of an image. Replace
the whole file path handling with Pillow and implement a real DCT watermark:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

def embed_message(input_path, message, output_path, key=0, delta=30):
    img = np.asarray(Image.open(input_path).convert("RGB"), dtype=np.uint8)
    h, w = img.shape[:2]
    n_blocks = (h // 8) * (w // 8)
    cap = (n_blocks - 16) // 8
    msg = message.encode("utf-8")
    if len(msg) > cap:
        raise ValueError(f"message too long: {len(msg)} > {cap} bytes")
    payload = len(msg).to_bytes(2, "big") + msg + b"\x00" * (cap - len(msg))
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    n_bits = len(bits)

    y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    y = y.astype(np.float64)
    b = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    blocks = dctn(b, axes=(-2, -1), norm="ortho")
    order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)
    for j in range(n_bits):
        sel = order[j::n_bits]
        t = blocks[sel, 2, 1] / delta
        k = 2.0 * np.round((t - bits[j]) / 2.0) + bits[j]
        blocks[sel, 2, 1] = k * delta
    y_new = idctn(blocks, axes=(-2, -1), norm="ortho")
    y_new = y_new.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
    out = np.clip(np.rint(img.astype(np.float64) + (y_new - y)[..., None]), 0, 255).astype(np.uint8)
    Image.fromarray(out).save(output_path, format="PNG")
```

Also provide the matching `extract` that decodes the 2-byte length then the message, and
wire both into argparse subcommands.
<!-- corpus:answer:end -->
