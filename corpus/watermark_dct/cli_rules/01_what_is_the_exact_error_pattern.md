---
id: watermark_dct/cli_rules/01_what_is_the_exact_error_pattern
category: cli_rule
domain: watermark_dct
split: train
tags:
- cli_rule
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
What is the exact error pattern of a failed CLI image watermark attempt to diagnose: input not decoded, output not a valid image, or extract returns wrong text?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
Diagnose in this order:

```python
# 1. IndexError: array is 1-dimensional -> np.fromfile on a PNG; fix with:
img = np.asarray(Image.open(path_in).convert("RGB"), dtype=np.uint8)

# 2. invalid output / PIL.UnidentifiedImageError -> np.savez wrote .npz; fix with:
Image.fromarray(out).save(path_out, format="PNG")

# 3. got='...' want='...' -> extra stdout; extract must only do:
print(message)

# 4. ImportError: cv2 not allowed -> use Pillow + scipy.fft.dctn/idctn instead
# 5. message-too-long / wrong length -> 2-byte header + cap = (n_blocks - 16) // 8
# 6. PSNR too low -> lower DELTA (24-26 >=42 dB, 30 ~41 dB, 34 ~40 dB) and verify
# 7. ValueError: too many values to unpack -> np.array(RGB) is (H,W,3); use h,w=img.shape[:2]
#    and operate on luma, never unpack the 3-channel shape
# 8. IndentationError after a fix -> replacement was pasted outside its block/into the
#    wrong function or its body is unindented; trust the traceback even if you think the
#    indentation is correct, re-read exact context/whitespace, fix it, compile, rerun CLI;
#    never insist indentation is correct without checking the actual file and command
# 9. NameError: name 'fft' is not defined -> API edit missing import; add
#    from scipy.fft import dctn, idctn and update both embed and extract call sites
# 10. AttributeError: numpy.fft has no attribute 'dctn' -> numpy has no DCT;
#     use scipy.fft dctn/idctn with axes=(-2,-1), norm="ortho" in both functions
# 11. embed succeeds but extract prints garbage -> no real bit encoding; never add a
#     constant to every block or threshold >1; use QIM parity, UTF-8 + 2-byte length
#     header, keyed repetition, and majority vote on matching side-info
# 12. exit 0 but extract prints blank/NUL -> bits treated as bytes or only LSB per byte;
#     use np.unpackbits/np.packbits, full bit loop, correct block indexing; add luma
#     residual to original RGB (not channel scaling) or PSNR collapses to ~8 dB
# 13. UnicodeDecodeError reading header / PSNR ~11 dB -> embed and extract block orders
#     or bit counts differ; use same order[j::n_bits] and cap_bytes, and true QIM:
#     q = rint(coef/DELTA); if q&1 != bit: q += 1; coef = q*DELTA; never clip q to 0..1
# 14. TypeError bitwise_and/floor-div float -> cast int(np.rint(c)) before >>/&/q&1;
#     never bitwise raw DCT floats; ljust((n_blocks//8)-2) drops header; pad to
#     cap_bytes with same n_bits/order[j::n_bits] in embed and extract
# 15. argparse error "--key is required" -> --key is optional integer default=0 for both
#     embed and extract; remove required=True and set default=0 in both parsers
# 16. ValueError truth value of an array is ambiguous at dct_block[0,0] > 1 -> RGB block
#     is (8,8,3) and fft2 leaves 3 channels; convert to 2D weighted luma first and use
#     scipy.fft dctn/idctn with QIM parity, not np.fft.fft2 or a raw DC threshold
# 17. usage error "required: mode" or extract asks for --output -> use add_subparsers
#     with per-subcommand args; embed needs --input --output --message, extract only
#     --input; --key is optional default=0 on both; never make --output global
# 18. extract prints None -> main printed args.message or never called extract;
#     call extract_message(img, key) and print its decoded return value; embed must
#     actually store length-framed message bits, not only alter DC by key % 256
# 19. name 'image_array' is not defined -> __main__ defines img_array; function local
#     parameter names do not exist in caller; use one consistent name in every branch
# 20. "Error extracting message: ..." on stdout with exit 0 -> broad except Exception
#     masks bugs and violates stdout/error contract; fix cause, print errors to stderr,
#     exit nonzero; never print errors or labels on stdout during extract
# 21. UnicodeDecodeError only on café/emoji -> header stored len(message) chars, not
#     len(raw) UTF-8 bytes; compute header/capacity/check/slice from raw bytes
# 22. extract stdout shows quotes/escapes like "say \"hi\"\nline2" -> print(repr/
#     json.dumps) instead of print(message); print decoded text directly, no strip/escape
# 23. input-untouched FAIL or input overwritten when --output == --input -> reject equal
#     resolved paths before saving, print to stderr and exit nonzero; never overwrite input
# 24. extract prints truncated prefix exit 0 -> embed sliced raw[:cap]; check
#     len(raw) > cap and raise ValueError("message too long"), never truncate
# 25. wrong key/unwatermarked garbage/UnicodeDecodeError -> blind header slice;
#     validate 1 <= n <= cap, strict decode, raise ValueError("corrupt") -> stderr nonzero;
#     never errors="ignore"/"replace"
# 26. reshape/ValueError odd dims or mode/alpha changed -> crop blocks h8/w8, paste
#     luma into full image; preserve L/RGB/RGBA mode/dims, don't force RGB
# 27. TypeError 0-d arrays at int(dct_block[0,0]) -> RGB 3D block; use 2D luma
#     before dctn; don't blame message_bytes
# 28. uint8 slice <- bytes int() ValueError; use np.frombuffer(raw,np.uint8);
#     header two-byte len(raw); dctn/idctn not whole-block overwrite
```
<!-- corpus:answer:end -->
