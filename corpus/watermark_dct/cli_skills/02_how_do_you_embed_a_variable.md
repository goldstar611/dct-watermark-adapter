---
id: watermark_dct/cli_skills/02_how_do_you_embed_a_variable
category: cli_skill
domain: watermark_dct
split: train
tags:
- cli_skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
How do you embed a variable-length UTF-8 message into an image whose capacity depends on its size, and decode it in extract without being told the length?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Store a 2-byte big-endian length header before the message bytes, pad to the image capacity,
and derive capacity from the number of 8x8 blocks on both sides:

```python
import numpy as np

def capacity(n_blocks):
    cap = (n_blocks - 16) // 8  # bytes available for the message text
    if cap < 1:
        raise ValueError("image too small")
    return cap

def make_payload(message, n_blocks):
    cap = capacity(n_blocks)
    msg = message.encode("utf-8")
    if len(msg) > cap:
        raise ValueError(f"message too long: {len(msg)} > {cap} bytes")
    payload = len(msg).to_bytes(2, "big") + msg + b"\x00" * (cap - len(msg))
    total_bits = 8 * len(payload)  # = 16 + 8 * cap
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:total_bits]
    return bits, total_bits

def read_payload(bits, n_blocks):
    cap = capacity(n_blocks)
    payload = np.packbits(bits).tobytes()[:2 + cap]
    n = int.from_bytes(payload[:2], "big")
    if n > cap:
        raise ValueError("corrupt watermark")
    return payload[2:2 + n].decode("utf-8")
```

`total_bits` must be computed from the image block count identically in embed and extract,
because extract does not receive the message or its length.
<!-- corpus:answer:end -->
