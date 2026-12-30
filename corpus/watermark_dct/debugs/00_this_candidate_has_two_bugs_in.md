---
id: watermark_dct/debugs/00_this_candidate_has_two_bugs_in
category: debug
domain: watermark_dct
split: train
tags:
- debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
This candidate has two bugs in its payload conversion: it iterates `bytes` with `ord(c)` (crashes with `TypeError: ord() expected string of length 1, but int found`) and its extract returns a `str` instead of exactly 16 `bytes`.

Broken snippet:
```python
payload_int = [ord(c) for c in payload]
...
result = ''.join(chr(b) for b in payload_bytes)
return result.encode('latin1').decode('utf-8')
```

Fix the bytes handling and return exactly 16 bytes.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Two bugs:
1. `payload` is `bytes`, so iterating yields `int` already; use `list(payload)` (never `ord`).
2. `extract` must return `bytes`, not `str`.

```python
import numpy as np

def payload_to_bits(payload: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))

def bits_to_payload(bits: np.ndarray, nbytes: int) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()[:nbytes]
```

Full corrected module (weighted luma, luma-residual RGB reconstruction, mid-band coefficient, repetition):

```python
import numpy as np
from scipy.fft import dctn, idctn

DELTA = 30
PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8
COEF = (2, 1)


def _to_blocks(y):
    h, w = y.shape
    return y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)


def _from_blocks(b, h, w):
    return b.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)


def _luma(img):
    return (
        0.299 * img[..., 0].astype(np.float64)
        + 0.587 * img[..., 1].astype(np.float64)
        + 0.114 * img[..., 2].astype(np.float64)
    )


def _order(n_blocks, key):
    return np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)


def embed(img, payload, key):
    img = np.asarray(img)
    h, w = img.shape[:2]
    y = _luma(img)
    blocks = dctn(_to_blocks(y), axes=(-2, -1), norm="ortho")
    bits = np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))
    order = _order(blocks.shape[0], key)
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        t = blocks[sel, COEF[0], COEF[1]] / DELTA
        k = 2.0 * np.round((t - bits[j]) / 2.0) + bits[j]
        blocks[sel, COEF[0], COEF[1]] = k * DELTA
    y_new = _from_blocks(idctn(blocks, axes=(-2, -1), norm="ortho"), h, w)
    out = img.astype(np.float64) + (y_new - y)[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def extract(img, key):
    img = np.asarray(img)
    blocks = dctn(_to_blocks(_luma(img)), axes=(-2, -1), norm="ortho")
    order = _order(blocks.shape[0], key)
    parity = np.rint(blocks[:, COEF[0], COEF[1]] / DELTA).astype(np.int64) & 1
    bits = np.zeros(N_BITS, dtype=np.uint8)
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        bits[j] = 1 if parity[sel].sum() * 2 > len(sel) else 0
    return np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
```
<!-- corpus:answer:end -->
