---
id: watermark_dct/cli_debugs/36_bytes_to_uint8_slice_assignment
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- numpy
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Running the embed command fails:

```
$ python watermark.py embed --input lenna.png --message "Lenna" --output wm.png
Traceback (most recent call last):
  File "watermark.py", line 44, in embed
    padded_message[2:2 + len(message_bytes)] = message_bytes
ValueError: invalid literal for int() with base 10: b'Lenna'
```

The relevant lines are:

```python
message_bytes = message.encode('utf-8')
padded_message = np.zeros(cap_bytes, dtype=np.uint8)
padded_message[2:2 + len(message_bytes)] = message_bytes
```

What causes the error and what is the minimal fix?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
A NumPy `uint8` array cannot be assigned a `bytes` object as a slice element: NumPy treats `b'Lenna'` as a scalar to convert to an integer, which fails with `ValueError: invalid literal for int() with base 10`.

Convert the bytes to a uint8 array before assigning:

```python
message_array = np.frombuffer(message_bytes, dtype=np.uint8)
padded_message[2:2 + len(message_array)] = message_array
```

Using `np.frombuffer` creates a zero-copy view with the correct byte dtype. Do not use `list(message_bytes)` or an `int` array, and do not assign the bytes object directly to a slice.
<!-- corpus:answer:end -->
