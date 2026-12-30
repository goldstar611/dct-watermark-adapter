---
id: watermark_dct/cli_debugs/22_a_cli_watermark_script_builds_payload
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script builds `payload = (len(raw).to_bytes(2, 'big') + raw).ljust((n_blocks // 8) - 2, b'\0')`, then extracts only `n_blocks // 8 - 2` blocks. Why is the watermark corrupt and what should the padding width be?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`(n_blocks // 8) - 2` is the message capacity, but it is being used as the width for
the **total** payload that still includes the 2-byte length header. `ljust` then drops
the last two payload bytes (the header or message tail) and embed/extract disagree by
16 bits. Pad the whole payload to `cap_bytes = n_blocks // 8` (equivalently, message
capacity `(n_blocks - 16) // 8` plus a 2-byte header):

```python
cap_bytes = n_blocks // 8                  # total payload incl. 2-byte length header
msg_cap = cap_bytes - 2                    # == (n_blocks - 16) // 8
raw = message.encode("utf-8")
if len(raw) > msg_cap:
    raise ValueError("message too long")
payload = len(raw).to_bytes(2, "big") + raw + b"\x00" * (msg_cap - len(raw))
assert len(payload) == cap_bytes
bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
n_bits = len(bits)                         # == 8 * cap_bytes <= n_blocks
```

Use the same `cap_bytes`, `msg_cap`, and `n_bits` in embed and extract; decode the first
2 bytes as the big-endian message length and validate it against `msg_cap`.
<!-- corpus:answer:end -->
