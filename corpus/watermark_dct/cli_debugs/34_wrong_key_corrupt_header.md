---
id: watermark_dct/cli_debugs/34_wrong_key_corrupt_header
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- corruption
- key
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark tool extracts with the wrong `--key` (or from an unwatermarked PNG) and
does not validate the decoded length header. Its extract ends with:

```python
payload = np.packbits(bits).tobytes()
n = int.from_bytes(payload[:2], "big")
return payload[2:2 + n].decode("utf-8")
```

With corrupt header bytes the same pattern reproduces:

```python
payload = b"\xff\xff" + bytes([0x80] * 20)
cap = 20
n = int.from_bytes(payload[:2], "big")   # 65535
payload[2:2 + n].decode("utf-8")
# UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80 in position 0: invalid start byte
```

Why can extraction print garbage or crash this way, and how should extract handle a
corrupt length header or wrong key?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Wrong key or unwatermarked bits produce a meaningless 2-byte header. Here `n = 65535`
exceeds `cap = 20`, so `payload[2:2 + n]` is silently clamped to the remaining bytes and
the strict UTF-8 decode fails with `UnicodeDecodeError`; for other bit patterns it may
decode to random text and exit 0.

Validate the header against capacity and convert decode failures into a clear corruption
error:

```python
payload = np.packbits(bits).tobytes()
n = int.from_bytes(payload[:2], "big")
if n < 1 or n > cap:
    raise ValueError("watermark payload is corrupt")
try:
    return payload[2:2 + n].decode("utf-8")
except UnicodeDecodeError as exc:
    raise ValueError("watermark payload is corrupt") from exc
```

`cap = (n_blocks - 16) // 8` must be derived from the image block count on both sides.
The CLI should report the error on stderr with a nonzero exit status; never decode with
`errors="ignore"`/`"replace"` or print unchecked bytes as the message.
<!-- corpus:answer:end -->
