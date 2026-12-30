---
id: watermark_dct/debugs/03_this_candidate_passes_a_16_byte
category: debug
domain: watermark_dct
split: train
tags:
- debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
This candidate passes a 16-byte payload task but crashes on a 32-byte payload task with:

ValueError: could not broadcast input array from shape (256,) into shape (128,)

The failing code:

```python
import numpy as np

N_BITS = 16 * 8  # 128, hardcoded for the 16-byte task

def embed(img, payload, key):
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))  # 256 for 32 bytes
    embed_bits = np.zeros(N_BITS, dtype=np.uint8)  # 128
    embed_bits[:] = bits                          # broadcast fails here
    order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(961)
    for j in range(N_BITS):
        sel = order[j::N_BITS]                    # N_BITS is 128, bits has 256
        # ... embed embed_bits[j] into sel ...

def extract(img, key):
    bits = np.zeros(N_BITS, dtype=np.uint8)  # 128
    ...
```

What is wrong, and how do you derive the bit count and block count consistently for a 32-byte task (or any payload size given in the spec)?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`N_BITS` is hardcoded to 16 bytes (128 bits) while `embed` unpacks 32 bytes (256 bits):
the fixed `embed_bits` buffer, `order[j::N_BITS]` slices, and extraction buffer all
disagree with `len(bits)`. Also `order` is hardcoded to 961 blocks, which only matches a
248x248 image.

Set the payload size from the task spec once and derive both bit and block counts from
the inputs:

```python
import numpy as np

PAYLOAD_BYTES = 32          # from the spec, e.g. "32-byte payload"
N_BITS = PAYLOAD_BYTES * 8  # 256

def _block_order(img, key):
    h, w = img.shape[:2]
    n_blocks = (h // 8) * (w // 8)
    return np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)

def embed(img, payload, key):
    payload = bytes(payload)
    assert len(payload) == PAYLOAD_BYTES
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    assert bits.shape[0] == N_BITS
    order = _block_order(img, key)
    for j in range(N_BITS):
        sel = order[j::N_BITS]      # every selected block gets bit j via QIM
        ...

def extract(img, key):
    order = _block_order(img, key)
    bits = np.zeros(N_BITS, dtype=np.uint8)
    # ... fill bits[j] via majority over order[j::N_BITS] ...
    return np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
```

Use `N_BITS` everywhere (bits array, `order[j::N_BITS]`, majority loop, and
`tobytes()[:PAYLOAD_BYTES]`); derive `n_blocks` from the image dimensions instead of
hardcoding 961, and never mix hardcoded 16-byte bit counts with the actual payload
length.
<!-- corpus:answer:end -->
