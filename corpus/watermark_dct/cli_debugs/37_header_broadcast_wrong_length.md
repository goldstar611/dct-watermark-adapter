---
id: watermark_dct/cli_debugs/37_header_broadcast_wrong_length
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- header
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
After fixing a bytes copy into a uint8 array, embed succeeds but extract returns an empty string for `"Lenna"`. The payload code is:

```python
message_bytes = message.encode('utf-8')
total_bytes = 2 + len(message_bytes)
padded_message = np.zeros(cap_bytes, dtype=np.uint8)
padded_message[:2] = (total_bytes >> 8) & 0xFF
padded_message[2:2 + len(message_bytes)] = np.frombuffer(message_bytes, dtype=np.uint8)
```

Extract reads `length = (payload[0] << 8) | payload[1]` and decodes `payload[2:2 + length]`. Why does it return `""`, and what should the header store?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Two header bugs:
- `padded_message[:2] = scalar` broadcasts one byte into both header slots. For `total_bytes = 7`, `(7 >> 8) & 0xFF` is `0`, so the header becomes `[0, 0]` and extract sees length 0.
- The header must store the message length, not `total_bytes = 2 + len(message)`, because extract already skips the 2-byte header and slices `payload[2:2 + length]`.

Write the two header bytes separately, ideally with `to_bytes`:

```python
header = len(message_bytes).to_bytes(2, "big")
padded_message[:2] = np.frombuffer(header, dtype=np.uint8)
padded_message[2:2 + len(message_bytes)] = np.frombuffer(message_bytes, dtype=np.uint8)
```

Then extract validates that the decoded length fits in the payload capacity before decoding those bytes. If the message is longer than 65535 bytes, reject it during embed.
<!-- corpus:answer:end -->
