---
id: watermark_dct/skills/15_length_guard_function_api
category: skill
domain: watermark_dct
split: train
tags:
- skill
- payload
- length
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
In the fixed-length function API, how do you derive the bit count from the payload and guard against a mismatched payload length instead of silently truncating or padding?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Fix the payload size as a module constant from the spec, derive `N_BITS` once, and raise
on any mismatch in both directions:

```python
import numpy as np

PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8

def payload_bits(payload):
    payload = bytes(payload)
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError(f"expected {PAYLOAD_BYTES} bytes, got {len(payload)}")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    if bits.size != N_BITS:
        raise ValueError("payload bit count mismatch")
    return bits

def bits_payload(bits):
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.size != N_BITS:
        raise ValueError("extracted bit count mismatch")
    return np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
```

`extract(img, key)` only receives the image and key, so it must use the same
`PAYLOAD_BYTES` / `N_BITS` constants rather than reading a length from the image. Never
pad or truncate a wrong-length payload silently: that shifts every later bit and either
corrupts the decoded bytes or hides a caller bug. For the CLI variable-length contract the
same idea uses a 2-byte header with `cap = (n_blocks - 16) // 8`, and both `embed` and
`extract` must raise on overflow (`len(msg) > cap`) rather than slicing the message.
<!-- corpus:answer:end -->
