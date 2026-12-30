---
id: watermark_dct/rules/01_list_the_do_don_t_checklist
category: rule
domain: watermark_dct
split: valid
tags:
- rule
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
List the do/don't checklist for implementing an 8x8 block DCT watermark module reliably.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Do:
- Import `from scipy.fft import dctn, idctn`; transform blocks with
  `dctn(blocks, axes=(-2, -1), norm="ortho")` and invert with `idctn`.
- Embed bits, not bytes: `np.unpackbits(np.frombuffer(bytes(payload), np.uint8))`.
- Use a mid-frequency coefficient such as `(2, 1)` (texture detail, spreads energy).
- Embed with QIM on the lattice `c' = DELTA * (2*np.round((c/DELTA - bit)/2) + bit)`;
  extract bit as `int(np.rint(c / DELTA)) & 1`.
- Repeat every bit over key-permuted blocks `order[j::N_BITS]` and majority-vote.
- Set `PAYLOAD_BYTES` from the spec and `N_BITS = PAYLOAD_BYTES * 8`; use them everywhere.
- Return `np.packbits(bits).tobytes()[:PAYLOAD_BYTES]` (bytes) from extract.
- Pick DELTA from the requirement: clean/high-PSNR -> 18-24; JPEG/noise -> 30-38; verify
  PSNR(original, out) >= required before returning.
- Rebuild RGB with `np.clip(np.rint(img + (y_new - y)[..., None]), 0, 255).astype(np.uint8)`.

Don't:
- Don't embed in the DC coefficient `(0, 0)` or whole bytes per block.
- Don't call `ord()` on `bytes`, don't iterate bytes as str, don't return `str`.
- Don't use `np.fft.dct`, `np.fft.dct2`, `scipy.fftpack.dct2` (they do not exist).
- Don't hardcode 128 bits or 16 bytes in extract; derive from `PAYLOAD_BYTES`.
- Don't keep state between embed and extract (separate processes).
<!-- corpus:answer:end -->
