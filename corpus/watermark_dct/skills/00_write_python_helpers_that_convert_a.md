---
id: watermark_dct/skills/00_write_python_helpers_that_convert_a
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Write Python helpers that convert a bytes payload to a numpy uint8 array of bits (0/1) and back to exact bytes.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
```python
import numpy as np

def bytes_to_bits(payload: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))

def bits_to_bytes(bits: np.ndarray, nbytes: int) -> bytes:
    b = np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()
    return b[:nbytes]
```
<!-- corpus:answer:end -->
