---
id: watermark_dct/cli_debugs/15_a_cli_watermark_script_exits_0
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script exits 0 but `extract` prints an empty line or NUL/control bytes instead of `lenna`. It embeds one LSB per payload byte and treats the 0/1 results as raw bytes:

```python
for i, idx in enumerate(order):
    if i >= len(payload):
        break
    bit = payload[i] & 1
    dct_block[2, 1] += 30 if bit else -30
...
extracted_bits = []
for i, idx in enumerate(order):
    if i >= 25:
        break
    extracted_bits.append(1 if round(coef / 30) % 2 == 1 else 0)
payload_bytes = bytes(extracted_bits)
header = int.from_bytes(payload_bytes[:2], 'big')
message = payload_bytes[2:2 + header].decode('utf-8')
```

Why is the header/output blank or NUL, and how should bit packing and length framing work?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Two bit-packing bugs cause this:

- `payload[i] & 1` writes only the low bit of each byte (dropping 7 bits) and stops after
  `len(payload)` blocks.
- `bytes(extracted_bits)` treats each 0/1 value as a whole byte, so the 2-byte header
  becomes `00 00`/`01 00` and decodes to an empty string or NUL.

Use bytes-level packing and a fixed capacity derived from the image on both sides:

```python
import numpy as np

cap = (n_blocks - 16) // 8          # message capacity in bytes
raw = message.encode("utf-8")
if len(raw) > cap:
    raise ValueError(f"message too long: {len(raw)} > {cap} bytes")
payload = len(raw).to_bytes(2, "big") + raw + b"\x00" * (cap - len(raw))
bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
n_bits = 16 + cap * 8               # == len(bits); embed all bits
...
data = np.packbits(out_bits).tobytes()   # extract exactly n_bits, then repack
n = int.from_bytes(data[:2], "big")
if n > cap:
    raise ValueError("corrupt watermark")
message = data[2:2 + n].decode("utf-8")
```

Embed and extract must use the same `n_bits` (derived from `n_blocks`),
`np.unpackbits`/`np.packbits`, and 2-byte big-endian UTF-8 length header.
<!-- corpus:answer:end -->
