---
id: watermark_dct/skills/08_a_watermark_extractor_returns_a_python
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A watermark extractor returns a Python str or a list of ints; the caller requires exact bytes. How should extract() return the payload?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`extract(img, key)` must return `bytes` of exactly `PAYLOAD_BYTES` length:

```python
import numpy as np

bits = np.zeros(PAYLOAD_BYTES * 8, dtype=np.uint8)
# ... fill bits ...
payload = np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
return payload
```

Do not return a `str` (no `.decode()`, no `''.join(chr(b) ...)`) and do not return a list.
Fix the length as a module constant `PAYLOAD_BYTES` from the spec, because `extract`
does not receive the payload.
<!-- corpus:answer:end -->
