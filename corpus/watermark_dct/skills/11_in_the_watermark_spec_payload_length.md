---
id: watermark_dct/skills/11_in_the_watermark_spec_payload_length
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
In the watermark spec, payload length is given in the prompt but extract(img, key) only receives the image and key. How does extract know how many bytes to return?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Fix the length as a module constant from the task spec, e.g.:

```python
PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8
```

`embed` should unpack `len(payload) * 8` bits (which equals `N_BITS`) and `extract` must
recover exactly `PAYLOAD_BYTES` bytes. The key is only for block ordering/seeding, not for
carrying data. Do not store lengths in files or globals: embed and extract run in separate
processes.
<!-- corpus:answer:end -->
