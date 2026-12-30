---
id: watermark_dct/debugs/04_a_candidate_on_a_16_byte
category: debug
domain: watermark_dct
split: train
tags:
- debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A candidate on a 16-byte task with Gaussian noise sigma 1.0 and PSNR >= 40 dB passes the noise attack but fails invisibility with psnr=38.45 (needs >= 40). It uses:

```python
DELTA = 40  # chosen for robustness against sigma=1 noise
PAYLOAD_BYTES = 16
COEF = (2, 1)
# ... QIM embed / majority-vote extract as usual ...
```

How do you fix it?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
DELTA 40 is far more robust than sigma 1.0 noise needs; it costs ~2.5 dB PSNR vs DELTA 30.
For PSNR >= 40 with a mild attack, lower DELTA to 30-32 (reference PSNR ~41-42 dB; keep
margin for simpler implementations) and keep the same QIM + repetition extraction:

```python
DELTA = 30
PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8
COEF = (2, 1)
```

With `order[j::N_BITS]` repetition across ~961 blocks, DELTA 30 survives sigma 1.0 noise
with BER well under 2%. General map: clean PSNR >= 42 -> DELTA 18-22; clean PSNR >= 40 ->
DELTA 28; sigma 1.0 / JPEG q90 with PSNR >= 40 -> DELTA 30-32; JPEG q60-75 / sigma 2.5 ->
DELTA 36-40 (only when PSNR >= 36-38). Always check PSNR(original, watermarked) against
the prompt threshold before returning; raise or lower DELTA until it clears.
<!-- corpus:answer:end -->
