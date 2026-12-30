---
id: watermark_dct/skills/09_why_use_mid_frequency_ac_coefficients
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Why use mid-frequency AC coefficients instead of the DC coefficient for DCT watermarking?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The DC coefficient is the block average: changing it shifts the whole 8x8 block's
brightness, visibly and with a large PSNR penalty (often < 30 dB). Mid-frequency AC
coefficients (e.g. `(2, 1)`, `(1, 2)`, `(2, 2)`) represent texture detail, spread the
change over the block's cosine basis, and survive JPEG reasonably well:

```python
COEF = (2, 1)  # never (0, 0)
```

Rewriting a coefficient spread over the whole block means a change of `delta` costs only
`delta**2 / 64` mean squared error per pixel, so PSNR stays ~39-45 dB.
<!-- corpus:answer:end -->
