---
id: watermark_dct/cli_debugs/30_unicode_message_char_length_header
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- unicode
- payload-length
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark tool embeds the message `café` (4 characters, 5 UTF-8 bytes) into a
96x96 PNG, but `extract` crashes with:

```
Traceback (most recent call last):
  File "watermark.py", line 47, in extract
    return payload[2:2 + n].decode("utf-8")
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xc3 in position 3: unexpected end of data
```

The payload code does:

```python
raw = message.encode("utf-8")
n = len(message)
payload = n.to_bytes(2, "big") + raw + b"\x00" * (cap - len(raw))
...
n = int.from_bytes(payload[:2], "big")
return payload[2:2 + n].decode("utf-8")
```

Why does `café` fail while `Hello` works, and how should the header and capacity be computed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`len(message)` counts Unicode code points, not UTF-8 bytes. `café` has 4 characters but
5 encoded bytes (`caf` + `0xc3 0xa9`), so the header says 4 and extraction slices `caf\xc3`,
splitting the two-byte `é` sequence and raising `UnicodeDecodeError`.

Always compute length, capacity, and slicing from the encoded bytes:

```python
raw = message.encode("utf-8")
if len(raw) > cap:
    raise ValueError(f"message too long: {len(raw)} > {cap} bytes")
payload = len(raw).to_bytes(2, "big") + raw.ljust(cap, b"\x00")
bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
...
n = int.from_bytes(payload[:2], "big")
if n < 1 or n > cap:
    raise ValueError("watermark payload is corrupt")
return payload[2:2 + n].decode("utf-8")
```

`cap = (n_blocks - 16) // 8` is a byte capacity too; `n_blocks` comes from the image shape.
Test non-ASCII text such as `café` or `☕` and confirm embed then extract prints the exact
same string.
<!-- corpus:answer:end -->
