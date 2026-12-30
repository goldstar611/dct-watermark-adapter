---
id: watermark_dct/cli_debugs/39_float_dc_bitwise_typeerror
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- numpy
- dct
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Extracting with a CLI watermark script crashes:

```
$ python watermark_v7.py extract --input out.png
Traceback (most recent call last):
  File "watermark_v7.py", line 152, in <module>
    extract_image(args.input, args.key)
  File "watermark_v7.py", line 106, in extract_image
    message_length = (dc_value // 256) & 0xFF
                     ~~~~~~~~~~~~~~~~~~^~~~~~
TypeError: ufunc 'bitwise_and' not supported for the input types, and the
inputs could not be safely coerced to any supported types according to the
casting rule ''safe''
```

The relevant code is:

```python
dct_block = dctn(block, axes=(-2, -1), norm="ortho")
dc_value = dct_block[0, 0]
message_length = (dc_value // 256) & 0xFF
message_length = (message_length << 8) | (dc_value & 0xFF)
```

Why is `&` failing, and what is the minimal fix?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`dctn` on the float luma block returns a `float64` coefficient. Floor division `dc_value // 256` keeps the result as `np.float64`, and NumPy bitwise `&`/`<<` do not accept floating-point values, so `(dc_value // 256) & 0xFF` raises `TypeError`.

Round and cast the coefficient to an integer before any shift, mask, or bitwise operation:

```python
dc_value = int(np.rint(dct_block[0, 0]))
message_length = (dc_value >> 8) & 0xFF
```

`np.rint` alone still returns a float; the `int(...)` cast (or `.astype(np.int64)`) is required. Apply the same cast to coefficients before bitwise parity operations in embed and extract; this fixes the crash, but the payload encoding still needs real per-bit storage across blocks.
<!-- corpus:answer:end -->
