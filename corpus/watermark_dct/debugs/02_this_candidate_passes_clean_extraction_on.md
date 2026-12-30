---
id: watermark_dct/debugs/02_this_candidate_passes_clean_extraction_on
category: debug
domain: watermark_dct
split: train
tags:
- debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
This candidate passes clean extraction on a 16-byte clean task that requires PSNR >= 42 dB, but gets PSNR = 40.64 dB. The task has no JPEG/noise attack. The module uses:

```python
DELTA = 30
PAYLOAD_BYTES = 16
COEF = (2, 1)
# ... QIM embed with DELTA ...
```

How do you fix the PSNR shortfall?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
With no attack in the spec, robustness is not needed; DELTA = 30 was chosen for noisy/JPEG
cases. PSNR scales as `PSNR ~= base + 20*log10(ref_delta / DELTA)`, so lowering DELTA
raises PSNR by about 20*log10(30/20) = 3.5 dB. For a clean PSNR >= 42 dB task pick
DELTA 18-24, then verify:

```python
DELTA = 20
PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8
COEF = (2, 1)

# in embed(), after building out (uint8) from y_new:
# mse = np.mean((img.astype(np.float64) - out.astype(np.float64)) ** 2)
# psnr = 99.0 if mse <= 1e-12 else 10.0 * np.log10(255.0 ** 2 / mse)
# assert psnr >= 42.0, f"psnr {psnr:.2f} too low; reduce DELTA"
```

Rule of thumb: clean / high-PSNR specs -> DELTA 18-24; JPEG or noise attacks -> DELTA
30-38. Keeping COEF = (2, 1), repetition over `order[j::N_BITS]`, and QIM bit embedding
unchanged, DELTA = 20 gives PSNR ~ 44 dB and exact clean extraction.
<!-- corpus:answer:end -->
