---
id: watermark_dct/cli_debugs/02_a_cli_watermark_tool_embeds_hello
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark tool embeds `Hello, World` correctly but crashes on longer messages with `ValueError: message too long`, and extraction returns garbage when the message length changes. The code uses:

```python
CAP = 16  # fixed bytes
msg_bytes = message.encode("utf-8")
if len(msg_bytes) > CAP:
    raise ValueError("message too long")
```

It must support at least 12 bytes on a 96x96 image and at least 25 bytes on a 128x160 image. How do you redesign the payload?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Derive capacity from the number of 8x8 blocks and store the message length inside the
watermark so extract can find the message:

```python
n_blocks = (h // 8) * (w // 8)   # 96x96 -> 144, 128x160 -> 320
cap = (n_blocks - 16) // 8       # 16 bytes at 96x96, 38 bytes at 128x160

msg = message.encode("utf-8")
if len(msg) > cap:
    raise ValueError(f"message too long: {len(msg)} > {cap} bytes")

payload = len(msg).to_bytes(2, "big") + msg + b"\x00" * (cap - len(msg))
# payload length is exactly 2 + cap bytes = 16 + cap*8 bits
bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:16 + cap * 8]
```

Extraction computes the same `cap` from the image dimensions, decodes 2-byte length `n`,
validates `n <= cap`, and returns `payload[2:2+n].decode("utf-8")`. Embed and extract must
use the same block count and bit count, because extract never sees the message length.
<!-- corpus:answer:end -->
