---
id: watermark_dct/cli_debugs/09_an_assistant_was_asked_to_replace
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
An assistant was asked to replace `np.fft.dct` with scipy's DCT. It edited embed to call `fft.dctn` and `fft.idctn`, but the module still imports only argparse, numpy, and PIL. Running embed now fails with:

Traceback (most recent call last):
  File "watermark.py", line 82, in <module>
    result_array = embed_watermark(img_array, args.message, args.key)
  File "watermark.py", line 23, in embed_watermark
    dct_block = fft.dctn(block_8x8, axes=(-2, -1), norm='ortho')
NameError: name 'fft' is not defined

What import and call fix is needed for embed, and where else must it be applied?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The edit used `fft.dctn`/`fft.idctn` without importing scipy.fft. Add the scipy
import at module top and call the functions directly (or import `fft` explicitly); use
the same `axes=(-2, -1)` / `norm="ortho"` in forward and inverse and update both embed
and extract call sites:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

# forward 8x8 block DCT:
dct_blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
# inverse after modifying coefficients:
y_new = idctn(dct_blocks, axes=(-2, -1), norm="ortho")
```

Do not leave a bare `fft.` prefix without `from scipy import fft`; do not call
`np.fft.dct`/`np.fft.dctn`. Update the imports and every call site, then run the CLI to
confirm embed and extract both start.
<!-- corpus:answer:end -->
