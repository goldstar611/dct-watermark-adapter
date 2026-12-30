---
id: watermark_dct/cli_debugs/23_a_cli_watermark_script_embeds_one
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script embeds one block per bit with `for j in range(n_bits): idx = order[j]` and extracts only `n_blocks // 8 - 2` blocks with `idx = order[j]`. Extraction returns garbage instead of the message. What is wrong with the bit/block mapping and how should it be fixed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Embed and extract use different bit counts and no repetition: embed writes `n_bits`
bits into the first `n_bits` permuted blocks, while extract reads only
`n_blocks // 8 - 2` bits from blocks with a different slice size, so the header and
payload bits never align. Derive one `n_bits` from the padded payload and use keyed
repetition with majority vote on both sides:

```python
cap_bytes = n_blocks // 8
raw = message.encode("utf-8")
if len(raw) > cap_bytes - 2:
    raise ValueError("message too long")
payload = (len(raw).to_bytes(2, "big") + raw).ljust(cap_bytes, b"\x00")
bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
n_bits = len(bits)                         # 8 * cap_bytes <= n_blocks
order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)

# embed: every bit goes into ALL blocks in its repetition slice
for j in range(n_bits):
    for idx in order[j::n_bits]:
        q = int(np.rint(blocks[idx, 2, 1] / DELTA))
        if (q & 1) != int(bits[j]):
            q += 1
        blocks[idx, 2, 1] = q * DELTA

# extract: same range(n_bits) and the SAME order[j::n_bits] slices
out_bits = []
for j in range(n_bits):
    vals = [int(np.rint(dct_blocks[idx, 2, 1] / DELTA)) & 1
            for idx in order[j::n_bits]]
    out_bits.append(1 if sum(vals) * 2 > len(vals) else 0)
```

Do not cap extraction at `n_blocks // 8 - 2` or use only `order[j]`; both functions must
use the identical `n_bits`, key, and `order[j::n_bits]` repetition.
<!-- corpus:answer:end -->
