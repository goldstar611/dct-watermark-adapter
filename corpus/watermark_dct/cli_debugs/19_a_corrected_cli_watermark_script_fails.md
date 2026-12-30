---
id: watermark_dct/cli_debugs/19_a_corrected_cli_watermark_script_fails
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A corrected CLI watermark script fails extraction with `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x94 in position 3: invalid start byte`. Embed writes bits to `block_idx = idx` (blocks `0..len(bits)-1`) while extract iterates all blocks in keyed `order`, and there is no fixed capacity or repetition. What is wrong and how should block ordering and capacity be fixed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Embed and extract traverse blocks in different orders and bit counts: writing blocks
`0..len(bits)-1` while reading all `n_blocks` in permuted `order` makes the header bytes
unrelated noise. Use a fixed total payload capacity derived from `n_blocks`, the same
bit count `n_bits`, and the same keyed repetition in both functions:

```python
import numpy as np

DELTA = 30
cap_bytes = n_blocks // 8                 # total payload bytes incl. 2-byte header
raw = message.encode("utf-8")
if len(raw) > cap_bytes - 2:
    raise ValueError("message too long")
payload = len(raw).to_bytes(2, "big") + raw + b"\x00" * (cap_bytes - 2 - len(raw))
bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
n_bits = len(bits)                        # == 8 * cap_bytes <= n_blocks
order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)

# embed: for each j, write bit j into every block in order[j::n_bits]
for j in range(n_bits):
    for idx in order[j::n_bits]:
        q = int(np.rint(blocks[idx, 2, 1] / DELTA))
        if (q & 1) != int(bits[j]):
            q += 1
        blocks[idx, 2, 1] = q * DELTA

# extract: same DCT blocks; for each j, majority-vote order[j::n_bits]
out_bits = []
for j in range(n_bits):
    vals = [int(np.rint(dct_blocks[idx, 2, 1] / DELTA)) & 1
            for idx in order[j::n_bits]]
    out_bits.append(int(sum(vals) * 2 > len(vals)))
data = np.packbits(out_bits).tobytes()
n = int.from_bytes(data[:2], "big")
if n > cap_bytes - 2:
    raise ValueError("corrupt watermark")
message = data[2:2 + n].decode("utf-8")
```

Use the same `cap_bytes`, `n_bits`, `DELTA`, and `order` in both functions, and add the
luma residual back to the original RGB image on embed.
<!-- corpus:answer:end -->
