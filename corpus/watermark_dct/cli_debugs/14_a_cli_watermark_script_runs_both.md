---
id: watermark_dct/cli_debugs/14_a_cli_watermark_script_runs_both
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script runs both subcommands without crashing, but `extract` prints garbage like `;¾j)Ã÷ xeÝ°<ÉÚ½µ8üOÅC2UA5Î` instead of the message `test`. Its core code does:

```python
img = np.array(Image.open(in_path).convert('L'))
...
block_dct = dctn(block, axes=(-2, -1), norm='ortho')
block_dct[1, 1] += 1.0 if binary_message else 0.0
...
block_dct = dctn(block, axes=(-2, -1), norm='ortho')
if block_dct[1, 1] > 1.0:
    extracted_bits.append('1')
else:
    extracted_bits.append('0')
```

Why is extraction garbage and how should embed/extract be fixed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The script never encodes the message bits:

- `if binary_message` is true for every block when the message is non-empty, so it adds
  the same `+1.0` to coefficient `[1,1]` everywhere; it does not write bit values.
- Checking `block_dct[1,1] > 1.0` is not a decoder for that perturbation; it produces
  arbitrary bits, and there is no length header or UTF-8 framing, so the result is garbage.
- Grayscale conversion loses color; use RGB luma plus residual and reconstruct RGB.
- `key` is unused; there is no repetition or majority vote.

Use real QIM parity on a consistent mid-frequency coefficient (`(2,1)`) with a UTF-8
payload framed by a 2-byte big-endian length, key-permuted blocks, and majority vote:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

DELTA = 30
COEF = (2, 1)

def _bits(message):
    raw = message.encode("utf-8")
    data = len(raw).to_bytes(2, "big") + raw
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))

def _embed_blocks(blocks, bits, key, n_blocks):
    blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
    order = np.random.default_rng(int(key)).permutation(n_blocks)
    for j, bit in enumerate(bits):
        for idx in order[j::len(bits)]:
            x = blocks[idx, COEF[0], COEF[1]]
            q = np.rint(x / DELTA)
            if int(q) % 2 != int(bit):
                blocks[idx, COEF[0], COEF[1]] = (q + 1) * DELTA
    return idctn(blocks, axes=(-2, -1), norm="ortho")

def _extract_bits(blocks, n_bits, key):
    blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
    order = np.random.default_rng(int(key)).permutation(len(blocks))
    bits = []
    for j in range(n_bits):
        vals = [int(np.rint(blocks[idx, COEF[0], COEF[1]] / DELTA)) & 1
                for idx in order[j::n_bits]]
        bits.append(int(sum(vals) > len(vals) / 2))
    return np.array(bits, dtype=np.uint8)
```

Extract the 2-byte length from the first 16 recovered bits, decode exactly that many
bytes with `bytes(np.packbits(bits).tolist()).decode("utf-8")`, and print only that
message. Validate with `embed --message test` then `extract`, checking exact output and
PSNR before saving.
<!-- corpus:answer:end -->
