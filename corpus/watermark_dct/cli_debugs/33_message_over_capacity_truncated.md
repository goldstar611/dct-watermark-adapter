---
id: watermark_dct/cli_debugs/33_message_over_capacity_truncated
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- capacity
- error-handling
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark tool silently truncates messages that do not fit. On a 96x96 image
(144 blocks, capacity `(144 - 16) // 8 = 16` bytes), it embeds this 47-byte message:

```
$ python watermark.py embed --input in.png --output out.png --message "This message is much longer than sixteen bytes!"
$ python watermark.py extract --input out.png
This message is 
```

The command exits 0 and extraction returns only the truncated prefix. `embed` contains:

```python
cap = 16
raw = message.encode("utf-8")[:cap]
payload = len(raw).to_bytes(2, "big") + raw + b"\x00" * (cap - len(raw))
```

Why is the result wrong, and what should happen when the message exceeds capacity?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Slicing `raw[:cap]` silently drops the rest of the message and stores the shortened length,
so extraction succeeds with the wrong text. The CLI contract requires rejecting messages
that exceed capacity, not truncating them.

Derive capacity from the block count and raise on overflow in `embed`:

```python
n_blocks = (h // 8) * (w // 8)
cap = (n_blocks - 16) // 8
if cap < 1:
    raise ValueError("image too small for a watermark")
raw = message.encode("utf-8")
if len(raw) > cap:
    raise ValueError(f"message too long: {len(raw)} > {cap} bytes")
payload = len(raw).to_bytes(2, "big") + raw.ljust(cap, b"\x00")
```

Let the error reach stderr with a nonzero exit status, and check capacity against UTF-8
byte length (`len(raw)`), not character count. `extract` should also validate
`1 <= n <= cap` before decoding instead of returning a truncated prefix.
<!-- corpus:answer:end -->
