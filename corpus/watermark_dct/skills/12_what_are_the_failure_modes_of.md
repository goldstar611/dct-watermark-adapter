---
id: watermark_dct/skills/12_what_are_the_failure_modes_of
category: skill
domain: watermark_dct
split: valid
tags:
- skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
What are the failure modes of writing payload bytes directly into DCT coefficients, and what scheme should replace it?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Writing `block[0,0] = byte` (DC) destroys brightness and PSNR and does not survive the
IDCT -> uint8 -> DCT roundtrip; extraction reads noisy coefficients and BER is ~0.5.
A byte per block is also fragile to any compression or noise.

Replace it with:
1. Convert payload to bits: `np.unpackbits(np.frombuffer(payload, dtype=np.uint8))`.
2. Embed one bit per (block, coefficient) with QIM in a mid-frequency coefficient `(2,1)`.
3. Repeat every bit across many key-permuted blocks (`order[j::N_BITS]`) and majority-vote.
4. Rebuild RGB from luma `img + (y_new - y_old)[..., None]`, clip and round to uint8.
<!-- corpus:answer:end -->
