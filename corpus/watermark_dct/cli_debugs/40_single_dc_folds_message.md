---
id: watermark_dct/cli_debugs/40_single_dc_folds_message
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- dct
- encoding
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
After fixing the float bitwise crash, extract returns garbage. The embedder folds the header and every message byte into one DCT coefficient:

```python
dct_block[0, 0] = (header[0] + key) % 256
for byte in message_bytes:
    dct_block[0, 0] = (dct_block[0, 0] * 256 + byte) % 256
```

Extract then tries to read a 2-byte length and each message byte from that same `dc_value`:

```python
message_length = (dc_value // 256) & 0xFF
message_length = (message_length << 8) | (dc_value & 0xFF)
for idx in range(2, 2 + message_length):
    message_bytes.append(dc_value & 0xFF)
```

Why is the message unrecoverable, and what encoding should replace it?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Each embed step reduces modulo 256 immediately, so every new byte discards the previous value; only the last byte remains and the header/length is gone. Extract also re-reads the same low byte for every index instead of getting distinct bits. Changing the DC coefficient alone also destroys image brightness and is not robust.

Replace it with a bit-level spread-spectrum mark:
- Build the payload as `len(raw).to_bytes(2, "big") + raw`, then pad with zero bits/bytes to the available block capacity.
- Convert the payload to bits (`np.unpackbits`) and place one bit per block across many 8x8 blocks.
- Use a mid-frequency coefficient such as `(2, 1)` with QIM parity, not DC: `q = int(np.rint(coef / DELTA))`; if `(q & 1) != bit`, adjust `q` by 1 for parity; set `coef = q * DELTA`.
- Repeat bits with a key-derived order (`order[j::n_bits]`) and majority-vote in extract; use the identical block order, coefficient, `DELTA`, and bit mapping in both functions.
- Transform all blocks with `dctn(..., axes=(-2, -1), norm="ortho")` and invert with `idctn`, then add the luma residual to the original RGB image so dimensions/mode are preserved and PSNR stays acceptable.
- In extract, validate the header length against capacity and decode the collected bytes strictly as UTF-8.
<!-- corpus:answer:end -->
