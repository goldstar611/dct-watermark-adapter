---
id: watermark_dct/skills/10_how_do_you_choose_the_qim
category: skill
domain: watermark_dct
split: train
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
How do you choose the QIM step DELTA for a target PSNR and robustness requirement?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Larger DELTA is more robust to JPEG/noise but lowers PSNR. Reference measurements on
~248x248 lenna with a 16-byte payload and QIM coefficient (2, 1) (simpler implementations
can sit ~1-2 dB lower):
- DELTA ~ 20-24 gives PSNR ~ 44-46 dB (high invisibility, clean or very mild attacks)
- DELTA ~ 28-30 gives PSNR ~ 42-43 dB (clean lower-threshold or mild noise)
- DELTA ~ 36-40 gives PSNR ~ 40-41 dB (stronger JPEG/noise; only with a lower PSNR threshold)

Estimate first: `PSNR ~= 44.0 + 20*log10(24 / DELTA)` (leave ~1-2 dB margin for simpler
implementations), then verify by computing PSNR between original and watermarked images.
Never encode whole bytes into one coefficient; encode bits with repetition so DELTA can
stay small, and pick lower DELTA for clean high-PSNR tasks.
<!-- corpus:answer:end -->
