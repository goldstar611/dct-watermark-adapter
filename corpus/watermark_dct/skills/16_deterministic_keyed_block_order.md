---
id: watermark_dct/skills/16_deterministic_keyed_block_order
category: skill
domain: watermark_dct
split: train
tags:
- skill
- key
- determinism
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
How do you make keyed 8x8 block ordering deterministic and identical across embed and extract processes, and why not use Python's hash() or a global random seed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Use a local `numpy.random.default_rng` generator seeded with a masked integer key, and call
the exact same helper with the exact same `n_blocks` and `key` in both directions:

```python
import numpy as np

def block_order(n_blocks, key):
    seed = int(key) & 0xFFFFFFFF
    return np.random.default_rng(seed).permutation(n_blocks)

# embed and extract both do:
# order = block_order(n_blocks, key)
# sel = order[j::N_BITS]
```

Rationale:
- `embed` and `extract` run in separate processes, so the order must be a pure function
  of `(n_blocks, key)` only; no saved state, files, or in-memory globals.
- `default_rng(seed)` with an explicit integer seed is reproducible across processes and
  independent of other numpy random calls.
- Python's built-in `hash()` is salted per process (`PYTHONHASHSEED`), so it would give
  different block orders in embed and extract and break extraction.
- Seeding global `np.random.seed(...)` or `random.seed(...)` is fragile: any other random
  call in between changes the state, and it silently perturbs unrelated code.
- Masking the key with `& 0xFFFFFFFF` gives a stable non-negative 32-bit seed for any
  Python integer, including large or negative values, while keeping distinct keys distinct.
<!-- corpus:answer:end -->
