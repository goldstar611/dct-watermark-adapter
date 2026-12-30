---
id: watermark_dct/cli_debugs/35_typeerror_0d_array_from_3d_block
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script crashes during embed:

```
Traceback (most recent call last):
  File "watermark_v8.py", line 132, in <module>
    marked_image = embed(img_array, args.message, args.key)
  File "watermark_v8.py", line 46, in embed
    dct_block[0, 0] = int(dct_block[0, 0]) + int(message_bytes[0])
TypeError: only 0-dimensional arrays can be converted to Python scalars
```

The script opens an RGB PNG with `img_array = np.array(img)`, loops over 8x8 positions, checks `block.shape == (8, 8)`, and otherwise slices an edge block with `image_array[i:i+8, j:]` before calling `dctn(block, norm='ortho')`. An assistant says the fix is to remove `int()` around `message_bytes[0]` because `dct_block[0, 0]` is a float/non-scalar. Is that diagnosis correct, and what is the real fix?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
No. `int(message_bytes[0])` is not the failing conversion; the traceback comes from `int(dct_block[0, 0])` on the left side. Removing the second `int()` changes nothing and the assistant's explanation is contradictory: `dct_block[0, 0]` cannot be both a scalar float and a non-scalar.

What actually happens:
- `img_array` is RGB, shape `(H, W, 3)`, so every `block` is `(8, 8, 3)`.
- `block.shape == (8, 8)` is false, so the code enters the broken edge branch and slices an entire row or column such as `image_array[i:i+8, j:]`, which is still 3D.
- `dctn(block, norm='ortho')` with default axes leaves the 3-element channel axis intact, so `dct_block[0, 0]` is a 3-element array. Calling `int()` on that array raises `TypeError: only 0-dimensional arrays can be converted to Python scalars`.

Fix the image pipeline, not the `message_bytes` cast:
- Open with `Image.open(...).convert("RGB")`, derive `h, w = img.shape[:2]`, and compute a 2D weighted luma channel (`0.299 R + 0.587 G + 0.114 B`).
- Split only the 2D luma into 8x8 blocks (reshape rows, 8, cols, 8, transpose to rows, cols, 8, 8, then flatten); pad/crop only to a multiple of 8 instead of slicing whole rows/columns.
- Transform 2D luma blocks with `scipy.fft.dctn(..., axes=(-2, -1), norm="ortho")` and invert with `idctn` on the same axes.
- Rebuild RGB by adding the luma residual to the original RGB image. Never call `int()` on an array and never embed by only adding to DC.
- Also use real argparse subcommands (`embed`/`extract`) rather than `--embed`/`--extract` flags, and verify shapes before embedding.
<!-- corpus:answer:end -->
