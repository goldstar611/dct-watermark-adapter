import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.harness import grade_cli_task, grade_task
from eval.tasks import build_prompt

TEMPLATE = '''import numpy as np
from scipy.fft import dctn, idctn

DELTA = {delta}
PAYLOAD_BYTES = {nbytes}
N_BITS = PAYLOAD_BYTES * 8
COEF = {coef}


def _to_blocks(y):
    h, w = y.shape
    return y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)


def _from_blocks(b, h, w):
    return b.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)


def _luma(img):
    return (
        0.299 * img[..., 0].astype(np.float64)
        + 0.587 * img[..., 1].astype(np.float64)
        + 0.114 * img[..., 2].astype(np.float64)
    )


def _order(n_blocks, key):
    return np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)


def embed(img, payload, key):
    img = np.asarray(img)
    h, w = img.shape[:2]
    y = _luma(img)
    blocks = dctn(_to_blocks(y), axes=(-2, -1), norm="ortho")
    bits = np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))
    order = _order(blocks.shape[0], key)
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        t = blocks[sel, COEF[0], COEF[1]] / DELTA
        k = 2.0 * np.round((t - bits[j]) / 2.0) + bits[j]
        blocks[sel, COEF[0], COEF[1]] = k * DELTA
    y_new = _from_blocks(idctn(blocks, axes=(-2, -1), norm="ortho"), h, w)
    out = img.astype(np.float64) + (y_new - y)[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def extract(img, key):
    img = np.asarray(img)
    blocks = dctn(_to_blocks(_luma(img)), axes=(-2, -1), norm="ortho")
    order = _order(blocks.shape[0], key)
    parity = (np.rint(blocks[:, COEF[0], COEF[1]] / DELTA).astype(np.int64)) & 1
    bits = np.zeros(N_BITS, dtype=np.uint8)
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        bits[j] = 1 if parity[sel].sum() * 2 > len(sel) else 0
    return np.packbits(bits).tobytes()
'''

FULL = [
    dict(key="clean16_d28", payload_bytes=16, psnr_min=40.0, delta=28, attacks=[], images=["lenna"], coef=(2, 1)),
    dict(key="clean16_d24", payload_bytes=16, psnr_min=42.0, delta=24, attacks=[], images=["lenna"], coef=(2, 1)),
    dict(key="clean16_d20", payload_bytes=16, psnr_min=43.0, delta=20, attacks=[], images=["lenna"], coef=(2, 1)),
    dict(key="jpeg85_d30", payload_bytes=16, psnr_min=40.0, delta=30,
         attacks=[{"kind": "jpeg", "quality": 85, "ber": 0.02}], images=["lenna"], coef=(2, 1)),
    dict(key="jpeg75_d34", payload_bytes=16, psnr_min=39.0, delta=34,
         attacks=[{"kind": "jpeg", "quality": 75, "ber": 0.02}], images=["lenna"], coef=(2, 1)),
    dict(key="jpeg55_d36", payload_bytes=16, psnr_min=37.0, delta=36,
         attacks=[{"kind": "jpeg", "quality": 55, "ber": 0.05}], images=["lenna"], coef=(2, 1)),
    dict(key="noise15_d32", payload_bytes=16, psnr_min=39.5, delta=32,
         attacks=[{"kind": "gauss", "sigma": 1.5, "ber": 0.02}], images=["lenna"], coef=(2, 1)),
    dict(key="noise25_d40", payload_bytes=16, psnr_min=37.5, delta=40,
         attacks=[{"kind": "gauss", "sigma": 2.5, "ber": 0.02}], images=["lenna"], coef=(2, 1)),
    dict(key="combo_d38", payload_bytes=16, psnr_min=38.0, delta=38,
         attacks=[{"kind": "jpeg", "quality": 80, "ber": 0.05}, {"kind": "gauss", "sigma": 2.0, "ber": 0.05}],
         images=["lenna"], coef=(2, 1)),
    dict(key="n8_d32", payload_bytes=8, psnr_min=39.5, delta=32, attacks=[], images=["lenna"], coef=(2, 1)),
    dict(key="n24_d34", payload_bytes=24, psnr_min=39.0, delta=34, attacks=[], images=["lenna"], coef=(2, 1)),
    dict(key="n32_d32", payload_bytes=32, psnr_min=39.5, delta=32, attacks=[], images=["lenna"], coef=(2, 1)),
    dict(key="synth_d30", payload_bytes=16, psnr_min=40.0, delta=30, attacks=[],
         images=["synth-a", "synth-b", "synth-c"], coef=(2, 1)),
    dict(key="coef32_d30", payload_bytes=16, psnr_min=40.0, delta=30, attacks=[],
         images=["lenna"], coef=(3, 2)),
    dict(key="hq425_d22", payload_bytes=16, psnr_min=42.5, delta=22, attacks=[],
         images=["lenna"], coef=(2, 1)),
    dict(key="hq440_d18", payload_bytes=16, psnr_min=44.0, delta=18, attacks=[],
         images=["lenna"], coef=(2, 1)),
    dict(key="clean8_d22", payload_bytes=8, psnr_min=42.0, delta=22, attacks=[],
         images=["lenna"], coef=(2, 1)),
    dict(key="clean32_d24", payload_bytes=32, psnr_min=41.0, delta=24, attacks=[],
         images=["lenna"], coef=(2, 1)),
    dict(key="clean16_d24_synth", payload_bytes=16, psnr_min=41.0, delta=24, attacks=[],
         images=["synth-a", "synth-b", "synth-c"], coef=(2, 1)),
    dict(key="noise1_d30", payload_bytes=16, psnr_min=40.0, delta=30,
         attacks=[{"kind": "gauss", "sigma": 1.0, "ber": 0.02}],
         images=["lenna"], coef=(2, 1)),
]

VALID_FULL = {"clean16_d20", "jpeg75_d34", "noise15_d32"}

SKILLS = [
    (
        "Write Python helpers that convert a bytes payload to a numpy uint8 array of bits (0/1) and back to exact bytes.",
        '''```python
import numpy as np

def bytes_to_bits(payload: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))

def bits_to_bytes(bits: np.ndarray, nbytes: int) -> bytes:
    b = np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()
    return b[:nbytes]
```''',
    ),
    (
        "How do you iterate a Python bytes object to get byte values, and how do you turn a list of ints back into bytes?",
        '''Iterating `bytes` yields `int` values 0-255, so do not call `ord()` on them:

```python
vals = list(payload)
assert all(isinstance(v, int) for v in vals)
```

To go back to bytes of a fixed length:

```python
payload = bytes(int(v) & 0xFF for v in vals)[:NBYTES].ljust(NBYTES, b"\\x00")
```''',
    ),
    (
        "Show the correct scipy calls to compute and invert an 8x8 block DCT over a 2D float image, and say which APIs are wrong.",
        '''Use `scipy.fft.dctn` / `scipy.fft.idctn` with `axes=(-2, -1)` and `norm="ortho"`:

```python
import numpy as np
from scipy.fft import dctn, idctn

def to_blocks(a):
    h, w = a.shape
    return a.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)

def from_blocks(b, h, w):
    return b.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)

blocks = dctn(to_blocks(a.astype(np.float64)), axes=(-2, -1), norm="ortho")
a2 = from_blocks(idctn(blocks, axes=(-2, -1), norm="ortho"), a.shape[0], a.shape[1])
```

Wrong: `np.fft.dct`, `np.fft.dct2`, `scipy.fftpack.dct2`, `scipy.fftpack.idct2` (they do not exist),
and calling `dctn` without `axes=(-2, -1)` (only transforms the last axis).''',
    ),
    (
        "Given an RGB uint8 image and a modified luma channel y_new, show how to rebuild the RGB image without color drift, and how to compute luma.",
        '''```python
import numpy as np

def luma(img):
    return (
        0.299 * img[..., 0].astype(np.float64)
        + 0.587 * img[..., 1].astype(np.float64)
        + 0.114 * img[..., 2].astype(np.float64)
    )

def with_luma(img, y_old, y_new):
    out = img.astype(np.float64) + (y_new - y_old)[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
```''',
    ),
    (
        "Implement QIM (quantization index modulation) for embedding and extracting a single bit in a real DCT coefficient with step DELTA.",
        '''```python
import numpy as np

def qim_embed(c, bit, delta):
    c = np.asarray(c, dtype=np.float64)
    t = c / delta
    k = 2.0 * np.round((t - bit) / 2.0) + bit
    return k * delta

def qim_extract(c, delta) -> np.ndarray:
    k = np.rint(np.asarray(c, dtype=np.float64) / delta).astype(np.int64)
    return (k & 1).astype(np.uint8)
```

Embedding sets the coefficient to the nearest value of the lattice with parity `bit`,
so extraction only needs to round `c / delta` and take the parity.''',
    ),
    (
        "How should a watermark repeat payload bits across many 8x8 blocks and decode them with majority vote, using a key for block ordering?",
        '''```python
import numpy as np

def decode_bits(parity, order, n_bits):
    bits = np.zeros(n_bits, dtype=np.uint8)
    for j in range(n_bits):
        sel = order[j::n_bits]
        bits[j] = 1 if parity[sel].sum() * 2 > len(sel) else 0
    return bits

def block_order(n_blocks, key):
    return np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)
```

Each bit j is written into every block in `order[j::n_bits]`, which spreads it over the
whole image and gives repetition against JPEG/noise.''',
    ),
    (
        "Write a PSNR function for two uint8 images using numpy.",
        '''```python
import numpy as np

def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))
```''',
    ),
    (
        "Show how to apply JPEG compression (PIL) and additive Gaussian noise attacks to a uint8 RGB array for testing watermark robustness.",
        '''```python
import io
import numpy as np
from PIL import Image

def jpeg_attack(img, quality):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

def noise_attack(img, sigma, seed=0):
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
```''',
    ),
    (
        "A watermark extractor returns a Python str or a list of ints; the caller requires exact bytes. How should extract() return the payload?",
        '''`extract(img, key)` must return `bytes` of exactly `PAYLOAD_BYTES` length:

```python
import numpy as np

bits = np.zeros(PAYLOAD_BYTES * 8, dtype=np.uint8)
# ... fill bits ...
payload = np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
return payload
```

Do not return a `str` (no `.decode()`, no `''.join(chr(b) ...)`) and do not return a list.
Fix the length as a module constant `PAYLOAD_BYTES` from the spec, because `extract`
does not receive the payload.''',
    ),
    (
        "Why use mid-frequency AC coefficients instead of the DC coefficient for DCT watermarking?",
        '''The DC coefficient is the block average: changing it shifts the whole 8x8 block's
brightness, visibly and with a large PSNR penalty (often < 30 dB). Mid-frequency AC
coefficients (e.g. `(2, 1)`, `(1, 2)`, `(2, 2)`) represent texture detail, spread the
change over the block's cosine basis, and survive JPEG reasonably well:

```python
COEF = (2, 1)  # never (0, 0)
```

Rewriting a coefficient spread over the whole block means a change of `delta` costs only
`delta**2 / 64` mean squared error per pixel, so PSNR stays ~39-45 dB.''',
    ),
    (
        "How do you choose the QIM step DELTA for a target PSNR and robustness requirement?",
        '''Larger DELTA is more robust to JPEG/noise but lowers PSNR. For Lenna-sized 8x8 DCT
block embedding with a mid-band coefficient, roughly:
- DELTA ~ 20-24 gives PSNR >= 42 dB (high invisibility, clean or very mild attacks)
- DELTA ~ 28-30 gives PSNR ~ 40 dB (light JPEG or mild noise)
- DELTA ~ 36-40 gives PSNR ~ 38 dB (JPEG q60-75, sigma 2-2.5 noise)

Estimate first: `PSNR ~= base + 20*log10(ref_delta / DELTA)`, then verify by computing
PSNR between original and watermarked images. Never encode whole bytes into one
coefficient; encode bits with repetition so DELTA can stay small.''',
    ),
    (
        "In the watermark spec, payload length is given in the prompt but extract(img, key) only receives the image and key. How does extract know how many bytes to return?",
        '''Fix the length as a module constant from the task spec, e.g.:

```python
PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8
```

`embed` should unpack `len(payload) * 8` bits (which equals `N_BITS`) and `extract` must
recover exactly `PAYLOAD_BYTES` bytes. The key is only for block ordering/seeding, not for
carrying data. Do not store lengths in files or globals: embed and extract run in separate
processes.''',
    ),
    (
        "What are the failure modes of writing payload bytes directly into DCT coefficients, and what scheme should replace it?",
        '''Writing `block[0,0] = byte` (DC) destroys brightness and PSNR and does not survive the
IDCT -> uint8 -> DCT roundtrip; extraction reads noisy coefficients and BER is ~0.5.
A byte per block is also fragile to any compression or noise.

Replace it with:
1. Convert payload to bits: `np.unpackbits(np.frombuffer(payload, dtype=np.uint8))`.
2. Embed one bit per (block, coefficient) with QIM in a mid-frequency coefficient `(2,1)`.
3. Repeat every bit across many key-permuted blocks (`order[j::N_BITS]`) and majority-vote.
4. Rebuild RGB from luma `img + (y_new - y_old)[..., None]`, clip and round to uint8.''',
    ),

    (
        "How should DELTA be chosen for an 8x8 block DCT QIM watermark task? Walk through the choices from high invisibility to high robustness and explain what each costs or buys.",
        '''DELTA is the QIM step size on a DCT coefficient. It trades invisibility against robustness:
- Increasing DELTA raises the quantisation margin (~DELTA/2 before a coefficient can cross to the
  wrong parity) but adds distortion. PSNR falls ~6 dB each time DELTA doubles:
  `PSNR ~= PSNR_ref + 20*log10(DELTA_ref / DELTA)`.
- Measured on ~248x248 lenna with a 16-byte payload and a mid-band coefficient (2, 1), QIM bits
  repeated across `order[j::N_BITS]` blocks:
  DELTA 18 -> ~45 dB, 22 -> ~44 dB, 24 -> ~43.3 dB, 26 -> ~42.5 dB, 30 -> ~41.3 dB,
  34 -> ~40.2 dB, 38 -> ~39.4 dB, 40 -> ~38.5 dB.
- Perturbations that must fit inside that margin: uint8 rounding + IDCT round-trip (small, ~1),
  JPEG compression, additive Gaussian noise (sigma), and clipping at 0/255 (worse at large DELTA).
- Repetition helps: each bit is written into every block of `order[j::N_BITS]` and extract
  majority-votes. Lenna 16 B = 128 bits over ~961 blocks gives ~7.5 repetitions; a 96x96 image
  has only 144 blocks (~1 repetition for 16 B), and 24-40 byte payloads also have fewer
  repetitions, so small images / large payloads need the upper end of each DELTA range.

Choose DELTA from the prompt (attacks listed + PSNR threshold):

```python
import numpy as np

# Clean task (no attack in the prompt): use low DELTA, just enough round-trip margin.
if psnr_min >= 44:
    DELTA = 18          # ~45 dB
elif psnr_min >= 42:
    DELTA = 22          # ~43-44 dB
elif psnr_min >= 40:
    DELTA = 28          # ~41 dB
else:
    DELTA = 30          # ~41 dB; e.g. clean PSNR >= 38-39 or large payloads

# Robustness required:
# JPEG q90 or Gaussian sigma 1.0, PSNR >= 40  -> DELTA = 30 (PSNR ~41.3, BER ~0)
# JPEG q70-85 or Gaussian sigma 1.5-2.0      -> DELTA = 32-36 (PSNR ~40-41)
# JPEG q60-70 or Gaussian sigma 2.0-3.0      -> DELTA = 36-40 (PSNR ~38-39)
```

Why each choice:
- DELTA 16-18: near-maximum invisibility, only safe for clean tasks with generous PSNR (>=44);
  any real attack or large payload will cause bit errors.
- DELTA 20-24: clean tasks requiring PSNR >= 41-43; plenty of margin for IDCT/uint8 rounding and
  clean extraction, but still too fragile for JPEG/noise.
- DELTA 28-30: clean tasks with lower PSNR floors and mild attacks. DELTA 30 is the sweet spot for
  sigma 1.0 noise with PSNR >= 40: ~41.3 dB clean PSNR and majority-vote BER ~0 after noise.
- DELTA 32-36: moderate attacks (JPEG q70-85, sigma 1.5-2); PSNR ~40-41 on lenna, so only use when
  the threshold is <= 40 (or ~39 with margin).
- DELTA 36-40: strong attacks (JPEG q60-70, sigma 2-3); distortion drops PSNR to ~38-39, so never
  use DELTA 34-40 for a clean task needing PSNR >= 40. DELTA 40 with sigma 1.0 and PSNR >= 40
  fails invisibility at ~38.5 dB even though the noise attack passes.

Always verify before returning: compute `psnr(original, out)` and compare with `psnr_min`; if it
is short, lower DELTA (e.g. 40 -> 30 for sigma 1.0 + PSNR >= 40) and re-check. Never use the DC
coefficient or whole-image DCT; keep COEF = (2, 1) and the key-permuted repetition scheme.''',
    ),
]
DEBUGS = [
    (
        "This candidate crashes with AttributeError: 'str' object has no attribute ... / returns a str from extract and uses ord() on bytes. Fix the bytes handling in extract so it returns exactly 16 bytes.\n\nBroken snippet:\n```python\npayload_int = [ord(c) for c in payload]\n...\nresult = ''.join(chr(b) for b in payload_bytes)\nreturn result.encode('latin1').decode('utf-8')\n```",
        '''Two bugs:
1. `payload` is `bytes`, so iterating yields `int` already; use `list(payload)` (never `ord`).
2. `extract` must return `bytes`, not `str`.

```python
import numpy as np

def payload_to_bits(payload: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))

def bits_to_payload(bits: np.ndarray, nbytes: int) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()[:nbytes]
```

Full corrected module (low-luma channel construction, mid-band coefficient, repetition):

```python
import numpy as np
from scipy.fft import dctn, idctn

DELTA = 30
PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8
COEF = (2, 1)


def _to_blocks(y):
    h, w = y.shape
    return y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)


def _from_blocks(b, h, w):
    return b.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)


def _luma(img):
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float64)


def _order(n_blocks, key):
    return np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)


def embed(img, payload, key):
    img = np.asarray(img)
    h, w = img.shape[:2]
    y = _luma(img)
    blocks = dctn(_to_blocks(y), axes=(-2, -1), norm="ortho")
    bits = np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))
    order = _order(blocks.shape[0], key)
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        t = blocks[sel, COEF[0], COEF[1]] / DELTA
        k = 2.0 * np.round((t - bits[j]) / 2.0) + bits[j]
        blocks[sel, COEF[0], COEF[1]] = k * DELTA
    y_new = _from_blocks(idctn(blocks, axes=(-2, -1), norm="ortho"), h, w)
    out = img.astype(np.float64) + (y_new - y)[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def extract(img, key):
    img = np.asarray(img)
    blocks = dctn(_to_blocks(_luma(img)), axes=(-2, -1), norm="ortho")
    order = _order(blocks.shape[0], key)
    parity = np.rint(blocks[:, COEF[0], COEF[1]] / DELTA).astype(np.int64) & 1
    bits = np.zeros(N_BITS, dtype=np.uint8)
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        bits[j] = 1 if parity[sel].sum() * 2 > len(sel) else 0
    return np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
```''',
    ),
    (
        "Candidate A has PSNR 5.3 dB and extract BER 0.52. It embeds payload bytes into the DC coefficient like this:\n\n```python\ndct_block[0, 0] = payload_int[byte_idx]\nt = 2 * round((c / delta - bit) / 2) + bit\n```\n\nWhy does it fail and what is the fix?",
        '''Writing bytes into the DC coefficient changes block brightness (PSNR collapse, 5-30 dB)
and the byte value is not recoverable after IDCT -> uint8 -> DCT. Also the QIM lattice
must use the same DELTA on both sides and only one bit per coefficient.

Fix: use a mid-frequency coefficient `(2, 1)` with QIM bit embedding, `DELTA` ~30, spread
each bit across `order[j::N_BITS]` blocks, majority vote in extract, and convert payload
with `np.unpackbits(np.frombuffer(payload, dtype=np.uint8))` / `np.packbits(...).tobytes()`.

Key parts:

```python
COEF = (2, 1)
DELTA = 30
# embed: per block, t = c / DELTA; k = 2*np.round((t - bit)/2) + bit; c = k * DELTA
# extract: bit = int(np.rint(c / DELTA)) & 1, then majority over order[j::N_BITS]
```''',
    ),
    (
        "This candidate passes clean extraction on a 16-byte clean task that requires PSNR >= 42 dB, but gets PSNR = 40.64 dB. The task has no JPEG/noise attack. The module uses:\n\n```python\nDELTA = 30\nPAYLOAD_BYTES = 16\nCOEF = (2, 1)\n# ... QIM embed with DELTA ...\n```\n\nHow do you fix the PSNR shortfall?",
        '''With no attack in the spec, robustness is not needed; DELTA = 30 was chosen for noisy/JPEG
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
unchanged, DELTA = 20 gives PSNR ~ 44 dB and exact clean extraction.''',
    ),
    (
        "This candidate passes a 16-byte payload task but crashes on a 32-byte payload task with:\n\nValueError: operands could not be broadcast together with shapes (256,) (128,)\n\nThe failing code:\n\n```python\nimport numpy as np\n\nN_BITS = 16 * 8  # hardcoded for the 16-byte task\n\ndef embed(img, payload, key):\n    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))  # 256 bits for 32 bytes\n    order = np.random.default_rng(key).permutation(961)\n    parity = np.zeros(len(bits), dtype=np.uint8)\n    for j in range(len(bits)):\n        sel = order[j::N_BITS]        # N_BITS is 128, bits has 256\n        parity[sel] = bits[j]\n\ndef extract(img, key):\n    bits = np.zeros(N_BITS, dtype=np.uint8)  # 128\n    ...\n```\n\nWhat is wrong and how do you fix it for any payload length?",
        '''`N_BITS` is hardcoded to 16 bytes (128 bits) while `embed` unpacks 32 bytes (256 bits):
the slice `order[j::N_BITS]` and the extraction buffer disagree with `len(bits)`.

Set the payload size from the task spec once and derive everything from it:

```python
import numpy as np

PAYLOAD_BYTES = 32          # from the spec, e.g. "32-byte payload"
N_BITS = PAYLOAD_BYTES * 8  # 256

def embed(img, payload, key):
    payload = bytes(payload)
    assert len(payload) == PAYLOAD_BYTES
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    assert bits.shape[0] == N_BITS
    order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(961)
    out = np.zeros(N_BITS, dtype=np.uint8)
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        out[j] = 1 if bits[j] else 0

def extract(img, key):
    bits = np.zeros(N_BITS, dtype=np.uint8)
    # ... fill bits via majority over order[j::N_BITS] ...
    return np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
```

Use `N_BITS` everywhere (bits array, `order[j::N_BITS]`, majority loop, and
`tobytes()[:PAYLOAD_BYTES]`); never mix hardcoded 16-byte bit counts with the actual
payload length.''',
    ),
]

RULES = [
    (
        "What must be true for embed(img, payload, key) to pass an invisibility check of PSNR >= 38 dB and exact clean extraction with a 16-byte payload?",
        '''Core requirements for a 16-byte clean 8x8-DCT watermark module:

```python
import numpy as np
from scipy.fft import dctn, idctn

DELTA = 28
PAYLOAD_BYTES = 16
N_BITS = PAYLOAD_BYTES * 8
COEF = (2, 1)

# embed: luma -> 8x8 blocks -> dctn(blocks, axes=(-2, -1), norm="ortho")
#   -> QIM bits in COEF with DELTA -> idctn -> rebuild RGB -> uint8
# extract: same blocks -> parity = np.rint(coeff / DELTA) & 1
#   -> majority over order[j::N_BITS] -> np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
```

- Luma only, mid-frequency coefficient `(2, 1)` (never DC), `DELTA` <= ~38.
- Repeat each of the 128 bits over key-permuted blocks `order[j::N_BITS]`; majority vote.
- Rebuild RGB: `np.clip(np.rint(img + (y_new - y)[..., None]), 0, 255).astype(np.uint8)`.
- Return `bytes` from extract; embed/extract stay stateless across processes; PSNR >= 38 dB.''',
    ),
    (
        "List the do/don't checklist for implementing an 8x8 block DCT watermark module reliably.",
        '''Do:
- Import `from scipy.fft import dctn, idctn`; transform blocks with
  `dctn(blocks, axes=(-2, -1), norm="ortho")` and invert with `idctn`.
- Embed bits, not bytes: `np.unpackbits(np.frombuffer(bytes(payload), np.uint8))`.
- Use a mid-frequency coefficient such as `(2, 1)` (texture detail, spreads energy).
- Embed with QIM on the lattice `c' = DELTA * (2*round((c/DELTA - bit)/2) + bit)`;
  extract bit as `int(round(c/DELTA)) & 1`.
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
- Don't keep state between embed and extract (separate processes).''',
    ),
    (
        "List the exact scipy and numpy calls for an 8x8 block DCT watermark module and the common wrong calls to avoid.",
        '''Use these exact calls:

```python
import numpy as np
from scipy.fft import dctn, idctn

blocks = dctn(blocks, axes=(-2, -1), norm="ortho")   # 8x8 block DCT
blocks = idctn(blocks, axes=(-2, -1), norm="ortho")  # inverse DCT
bits = np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))
payload = np.packbits(bits).tobytes()[:PAYLOAD_BYTES]
out = np.clip(np.rint(x), 0, 255).astype(np.uint8)
```

Avoid: `np.fft.dct`, `np.fft.dct2`, `scipy.fftpack.dct2`, `scipy.fftpack.idct2`,
`ord(c)` on bytes, returning `str`, and using `(0, 0)` as the embedding coefficient.''',
    ),
]


CLI_TEMPLATE = r'''import argparse
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

DELTA = {delta}
COEF = {coef}


def _dct_blocks(y):
    h, w = y.shape
    b = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    return dctn(b, axes=(-2, -1), norm="ortho")


def _idct_blocks(b, h, w):
    y = idctn(b, axes=(-2, -1), norm="ortho")
    return y.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)


def _luma(img):
    return (
        0.299 * img[..., 0].astype(np.float64)
        + 0.587 * img[..., 1].astype(np.float64)
        + 0.114 * img[..., 2].astype(np.float64)
    )


def _order(n_blocks, key):
    return np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)


def _capacity(n_blocks):
    cap = (n_blocks - 16) // 8
    if cap < 1:
        raise ValueError("image too small for a watermark")
    return cap


def embed(path_in, path_out, message, key):
    img = np.asarray(Image.open(path_in).convert("RGB"), dtype=np.uint8)
    h, w = img.shape[:2]
    n_blocks = (h // 8) * (w // 8)
    cap = _capacity(n_blocks)
    msg = message.encode("utf-8")
    if len(msg) > cap:
        raise ValueError(f"message too long: {{len(msg)}} > {{cap}} bytes")
    total_bits = 16 + cap * 8
    payload = len(msg).to_bytes(2, "big") + msg + b"\\x00" * (cap - len(msg))
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:total_bits]
    y = _luma(img)
    blocks = _dct_blocks(y)
    order = _order(n_blocks, key)
    for j in range(total_bits):
        sel = order[j::total_bits]
        t = blocks[sel, COEF[0], COEF[1]] / DELTA
        k = 2.0 * np.round((t - bits[j]) / 2.0) + bits[j]
        blocks[sel, COEF[0], COEF[1]] = k * DELTA
    y_new = _idct_blocks(blocks, h, w)
    out = img.astype(np.float64) + (y_new - y)[..., None]
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    Image.fromarray(out).save(path_out, format="PNG")


def extract(path_in, key):
    img = np.asarray(Image.open(path_in).convert("RGB"), dtype=np.uint8)
    h, w = img.shape[:2]
    n_blocks = (h // 8) * (w // 8)
    cap = _capacity(n_blocks)
    total_bits = 16 + cap * 8
    blocks = _dct_blocks(_luma(img))
    order = _order(n_blocks, key)
    parity = np.rint(blocks[:, COEF[0], COEF[1]] / DELTA).astype(np.int64) & 1
    bits = np.zeros(total_bits, dtype=np.uint8)
    for j in range(total_bits):
        sel = order[j::total_bits]
        bits[j] = 1 if parity[sel].sum() * 2 > len(sel) else 0
    payload = np.packbits(bits).tobytes()
    n = int.from_bytes(payload[:2], "big")
    if n > cap:
        raise ValueError("watermark payload is corrupt")
    return payload[2:2 + n].decode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ep = sub.add_parser("embed")
    ep.add_argument("--input", required=True)
    ep.add_argument("--output", required=True)
    ep.add_argument("--message", required=True)
    ep.add_argument("--key", type=int, default=0)
    xp = sub.add_parser("extract")
    xp.add_argument("--input", required=True)
    xp.add_argument("--key", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "embed":
        embed(args.input, args.output, args.message, args.key)
    else:
        print(extract(args.input, args.key))


if __name__ == "__main__":
    main()
'''

CLI_FULL = [
    dict(key="cli_d34_p39", delta=34, coef=(2, 1), psnr_min=39.0),
    dict(key="cli_d30_p40", delta=30, coef=(2, 1), psnr_min=40.0),
    dict(key="cli_d26_p42", delta=26, coef=(2, 1), psnr_min=42.0),
    dict(key="cli_d24_p425", delta=24, coef=(2, 1), psnr_min=42.5),
]

CLI_SKILLS = [
    (
        "Show how to read an image file (PNG) into a numpy uint8 RGB array and write a numpy RGB array back out as a valid image file using Pillow.",
        '''```python
import numpy as np
from PIL import Image

img = np.asarray(Image.open("input.png").convert("RGB"), dtype=np.uint8)  # (H, W, 3)

Image.fromarray(out.astype(np.uint8)).save("output.png", format="PNG")
```''',
    ),
    (
        "Write the argparse skeleton for a command line tool with two subcommands: embed (--input --output --message --key, key default 0) and extract (--input --key, key default 0). On extract, print only the recovered text.",
        '''```python
import argparse

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ep = sub.add_parser("embed")
    ep.add_argument("--input", required=True)
    ep.add_argument("--output", required=True)
    ep.add_argument("--message", required=True)
    ep.add_argument("--key", type=int, default=0)
    xp = sub.add_parser("extract")
    xp.add_argument("--input", required=True)
    xp.add_argument("--key", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "embed":
        embed(args.input, args.output, args.message, args.key)
    else:
        print(extract(args.input, args.key))

if __name__ == "__main__":
    main()
```''',
    ),
    (
        "How do you embed a variable-length UTF-8 message into an image whose capacity depends on its size, and decode it in extract without being told the length?",
        '''Store a 2-byte big-endian length header before the message bytes, pad to the image capacity,
and derive capacity from the number of 8x8 blocks on both sides:

```python
import numpy as np

def capacity(n_blocks):
    cap = (n_blocks - 16) // 8  # bytes available for the message text
    if cap < 1:
        raise ValueError("image too small")
    return cap

def make_payload(message, n_blocks):
    cap = capacity(n_blocks)
    msg = message.encode("utf-8")
    if len(msg) > cap:
        raise ValueError(f"message too long: {len(msg)} > {cap} bytes")
    payload = len(msg).to_bytes(2, "big") + msg + b"\\x00" * (cap - len(msg))
    total_bits = 8 * len(payload)  # = 16 + 8 * cap
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:total_bits]
    return bits, total_bits

def read_payload(bits, n_blocks):
    cap = capacity(n_blocks)
    payload = np.packbits(bits).tobytes()[:2 + cap]
    n = int.from_bytes(payload[:2], "big")
    if n > cap:
        raise ValueError("corrupt watermark")
    return payload[2:2 + n].decode("utf-8")
```

`total_bits` must be computed from the image block count identically in embed and extract,
because extract does not receive the message or its length.''',
    ),
    (
        "A CLI watermark tool must not modify the input file and must handle PNGs that are grayscale (mode L) or have alpha (RGBA). Show the safe loading/saving pattern.",
        '''Load into memory and always normalize to RGB, then write only to the output path:

```python
import numpy as np
from PIL import Image

def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

def save_png(path, arr):
    Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(path, format="PNG")
```

Never open the input in `"r+b"`/write mode, never overwrite `--input`, and use the format
that matches the output extension (`format="PNG"` for `.png`).''',
    ),
    (
        "Write a PSNR helper for two uint8 RGB arrays and explain how to pick DELTA for a CLI tool whose PSNR requirement is given in the prompt.",
        '''```python
import numpy as np

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))
```

For 8x8 block QIM on luma (coefficient `(2, 1)`), measured PSNR:
DELTA 24 -> ~43 dB, DELTA 26 -> ~42.5 dB, DELTA 30 -> ~41 dB, DELTA 34 -> ~40 dB.
Pick DELTA from the requirement using the measured table: PSNR 37-39 -> DELTA 32-34; PSNR
40 -> DELTA 28-30; PSNR 41-42 -> DELTA 24-26; PSNR >= 43 -> DELTA 20-24. Then assert
`psnr(original, watermarked) >= required` before saving. Never pick DELTA 34-38 for a
clean task that requires PSNR >= 40 without checking the resulting PSNR.''',
    ),
    (
        "Which libraries may a CLI watermark program import, and how do you do file I/O and DCT with them?",
        '''Allowed: numpy, scipy (`scipy.fft.dctn`, `scipy.fft.idctn`), and Pillow (`PIL.Image`).
Blocked: cv2/OpenCV, skimage, imageio, matplotlib, torch.

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

img = np.asarray(Image.open(path_in).convert("RGB"), dtype=np.uint8)
# 8x8 block DCT: dctn(blocks, axes=(-2, -1), norm="ortho"), inverse with idctn(...)
Image.fromarray(out).save(path_out, format="PNG")
```

Do not use `np.fromfile` on PNG files: it returns raw compressed bytes, not pixels.''',
    ),
]

CLI_DEBUGS = [
    (
        "This CLI script crashes on a PNG input with:\n\nTraceback (most recent call last):\n  File \"watermark.py\", line 26, in embed_message\n    img_float[0, 0] += int(bits[0]) / 255\nIndexError: too many indices for array: array is 1-dimensional, but 2 were indexed\n\nIt starts with:\n\n```python\nimg = np.array(np.fromfile(image_path, dtype=np.uint8))\nimg_float = img.astype(np.float32)\n# ... modifies img_float[0, 0] ...\nnp.savez_compressed(output_path, data=img_float)\n```\n\nWhat is wrong and what needs to change?",
        '''`np.fromfile` on a PNG reads the raw compressed file bytes (signature + chunks) as a 1D
array, not decoded pixels; it also saves an `.npz` archive instead of an image. Replace
the whole file path handling with Pillow and implement a real DCT watermark:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

def embed_message(input_path, message, output_path, key=0, delta=30):
    img = np.asarray(Image.open(input_path).convert("RGB"), dtype=np.uint8)
    h, w = img.shape[:2]
    n_blocks = (h // 8) * (w // 8)
    cap = (n_blocks - 16) // 8
    msg = message.encode("utf-8")
    if len(msg) > cap:
        raise ValueError(f"message too long: {len(msg)} > {cap} bytes")
    payload = len(msg).to_bytes(2, "big") + msg + b"\\x00" * (cap - len(msg))
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    n_bits = len(bits)

    y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    y = y.astype(np.float64)
    b = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    blocks = dctn(b, axes=(-2, -1), norm="ortho")
    order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)
    for j in range(n_bits):
        sel = order[j::n_bits]
        t = blocks[sel, 2, 1] / delta
        k = 2.0 * np.round((t - bits[j]) / 2.0) + bits[j]
        blocks[sel, 2, 1] = k * delta
    y_new = idctn(blocks, axes=(-2, -1), norm="ortho")
    y_new = y_new.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
    out = np.clip(np.rint(img.astype(np.float64) + (y_new - y)[..., None]), 0, 255).astype(np.uint8)
    Image.fromarray(out).save(output_path, format="PNG")
```

Also provide the matching `extract` that decodes the 2-byte length then the message, and
wire both into argparse subcommands.''',
    ),
    (
        "A CLI program runs successfully but `PIL.Image.open(output_path)` fails: the output file is not a valid image. The script ends with:\n\n```python\nnp.savez_compressed(output_path, data=out)\n```\n\nIt was invoked as `python watermark.py embed --input in.png --output out.png --message hi`. Fix the output step and state which format to use.",
        '''`np.savez_compressed` writes an `.npz` numpy archive (raw bytes, not pixels) even if the path
ends in `.png`. Decode/encode pixels with Pillow:

```python
import numpy as np
from PIL import Image

out = np.clip(np.rint(out), 0, 255).astype(np.uint8)  # (H, W, 3) RGB
Image.fromarray(out).save(output_path, format="PNG")
```

The output must be a real image file (PNG for `.png`), with the same width and height as the
input. Do not use `np.save`/`np.savez` or write raw pixel bytes with `tofile` for the output
image path.''',
    ),
    (
        "A CLI watermark tool embeds `Hello, World` correctly but crashes on longer messages with `ValueError: message too long`, and extraction returns garbage when the message length changes. The code uses:\n\n```python\nCAP = 16  # fixed bytes\nmsg_bytes = message.encode(\"utf-8\")\nif len(msg_bytes) > CAP:\n    raise ValueError(\"message too long\")\n```\n\nIt must support at least 12 bytes on a 96x96 image and at least 25 bytes on a 128x160 image. How do you redesign the payload?",
        '''Derive capacity from the number of 8x8 blocks and store the message length inside the
watermark so extract can find the message:

```python
n_blocks = (h // 8) * (w // 8)   # 96x96 -> 144, 128x160 -> 320
cap = (n_blocks - 16) // 8       # 16 bytes at 96x96, 38 bytes at 128x160

msg = message.encode("utf-8")
if len(msg) > cap:
    raise ValueError(f"message too long: {len(msg)} > {cap} bytes")

payload = len(msg).to_bytes(2, "big") + msg + b"\\x00" * (cap - len(msg))
# payload length is exactly 2 + cap bytes = 16 + cap*8 bits
bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:16 + cap * 8]
```

Extraction computes the same `cap` from the image dimensions, decodes 2-byte length `n`,
validates `n <= cap`, and returns `payload[2:2+n].decode("utf-8")`. Embed and extract must
use the same block count and bit count, because extract never sees the message length.''',
    ),
    (
        "The CLI tool starts with `import cv2` and fails with `ImportError: module 'cv2' is not allowed in this task`. It uses cv2.imread/cv2.imwrite/cv2.dct. Rewrite the imports and calls using allowed libraries.",
        '''Use Pillow for image file I/O and scipy.fft for the 8x8 block DCT:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

img = np.asarray(Image.open(path_in).convert("RGB"), dtype=np.uint8)
# blocks: (n_blocks, 8, 8) view of luma; dctn(blocks, axes=(-2, -1), norm="ortho")
# inverse: idctn(blocks, axes=(-2, -1), norm="ortho")
Image.fromarray(out).save(path_out, format="PNG")
```

Allowed third-party libraries are numpy, scipy and Pillow; cv2/OpenCV, skimage, imageio,
matplotlib and torch are blocked by the grader.''',
    ),
    (
        "A CLI watermark program's `extract` command prints `Extracted message: Hello, World` to stdout. The grader reports `extract-exact: FAIL got='Extracted message: Hello, World' want='Hello, World'`. How do you fix this?",
        '''`extract` must print the exact recovered message and nothing else on stdout:

```python
def main():
    ...
    if args.cmd == "extract":
        message = extract(args.input, args.key)
        print(message)          # only the message (+ newline)
```

Do not add labels, prompts, debug lines, progress bars or extra prints in extract. Send
diagnostics/errors to stderr via `print(..., file=sys.stderr)` or `raise`, and use exit
status 0 only on success.''',
    ),
]

CLI_RULES = [
    (
        "List the requirements checklist for the CLI watermark program: arguments, file handling, output format, invisibility, and extraction.",
        '''Required CLI and file flow:

```python
import argparse
import numpy as np
from PIL import Image

# python watermark.py embed --input IN --output OUT --message TEXT [--key INT]
# python watermark.py extract --input IN [--key INT]
img = np.asarray(Image.open(path_in).convert("RGB"), dtype=np.uint8)
# ... 8x8 DCT watermark: scipy.fft.dctn/idctn(..., axes=(-2, -1), norm="ortho") ...
Image.fromarray(out).save(path_out, format="PNG")
print(extract(path_in, key))   # extract prints only the message
```

- argparse subcommands `embed` / `extract`; `--key` integer default 0.
- Variable UTF-8 messages: 2-byte length header, `cap = (n_blocks - 16) // 8`, pad to cap;
  at least 12 B at 96x96 and 25 B at 128x160.
- Luma only, QIM bits in coefficient `(2, 1)`, key-permuted block order, majority vote.
- PSNR: DELTA 24-26 -> ~42-43 dB, 30 -> ~41 dB, 34 -> ~40 dB; verify before saving.
- `extract` prints only the message to stdout; errors to stderr; exit 0 on success.
- Each print/save line appears once (no duplicated print statements); embed prints at most one line.
- Never modify the input file; never use `np.fromfile` on PNGs or `np.savez` for output.
- numpy, scipy and Pillow only; cv2, skimage, imageio, matplotlib, torch are blocked.''',
    ),
    (
        "What is the exact error pattern of a failed CLI image watermark attempt to diagnose: input not decoded, output not a valid image, or extract returns wrong text?",
        '''Diagnose in this order:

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
```''',
    ),
]


CLI_DEBUGS += [
    (
        "A CLI watermark script produces output visibly corrupted with a strong red hue: PSNR is only ~8 dB and the RGB means are badly shifted. It contains:\n\n```python\nfrom scipy.fftpack import dctn\nimg_float = np.array(Image.open(in_path)).astype(np.float32)\ndct_image = dctn(img_float, norm='ortho')          # forward, default axes\ndct_image[0, 0] += bit / 255                       # embed bits in DC only\nmodified = dctn(dct_image, norm='ortho', axes=(0, 1))  # wrong inverse\nImage.fromarray(np.clip(modified, 0, 255).astype(np.uint8)).save(out_path)\n```\n\nWhy is the image ruined and how do you fix it?",
        '''Three bugs combine to destroy the pixels:
1. `dctn(img_float, norm="ortho")` with no `axes` transforms only the last axis (1D along width),
   while the second call transforms `axes=(0, 1)` (2D) and uses `dctn` instead of `idctn`. The
   result is not an inverse transform: values blow up and clip, shifting channel means (red cast,
   PSNR ~6-9 dB).
2. The image is RGB, not 8x8 blocks, and the message is added to a single DC value instead of
   QIM bits in a mid-frequency coefficient.
3. There is no extract function and the message is not packed with a length header.

Fix with Pillow + scipy.fft, luma-only 8x8 blocks, `idctn` on the SAME axes, QIM + repetition:

```python
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

DELTA = 30
COEF = (2, 1)

img = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.uint8)
h, w = img.shape[:2]
y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
y = y.astype(np.float64)
blocks = y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
blocks = dctn(blocks, axes=(-2, -1), norm="ortho")
# ... QIM embed bits in blocks[:, COEF[0], COEF[1]] with DELTA order[j::n_bits] ...
y_new = idctn(blocks, axes=(-2, -1), norm="ortho")
y_new = y_new.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
out = np.clip(np.rint(img.astype(np.float64) + (y_new - y)[..., None]), 0, 255).astype(np.uint8)
Image.fromarray(out).save(out_path, format="PNG")
```

Forward and inverse must use the same `dctn`/`idctn(..., axes=(-2, -1), norm="ortho")` pair and
only the luma residual `(y_new - y)` is added back, so colors stay intact and PSNR stays ~41 dB.''',
    ),
    (
        "A CLI watermark script prints `Message embedded and saved to test.png` twice when run once. The code has:\n\n```python\n    modified_img.save(output_path)\n    print(f\"Message embedded and saved to {output_path}\")\n    print(f\"Message embedded and saved to {output_path}\")\n```\n\nWhat is wrong and what should embed/extract print?",
        '''The `print` statement is duplicated (copy/paste generation bug). Emit it once; better, keep
`embed` quiet or print at most one short line, and make `extract` print only the recovered message:

```python
    modified_img.save(output_path)
    print(f"Message embedded and saved to {output_path}")   # once only
```

For `extract`:

```python
    print(extract(input_path, key))   # exact message, nothing else on stdout
```

Never duplicate statements in the generated file: a repeated `print` is harmless noise here but
duplicated save/logic lines are a sign of generation stutter. `extract` stdout must be exactly
the message (one trailing newline); send errors to stderr.''',
    ),
]

CLI_SHORT = {
    "key": "cli_short_d30",
    "delta": 30,
    "coef": (2, 1),
    "psnr_min": 38.0,
    "prompt": (
        "Write a Python program to embed a customizable text message into an image as an "
        "invisible watermark using a DCT transform, and extract it again. The input and "
        "output image file paths and the message must be controlled via command line "
        "arguments. Output a valid image file. Use numpy, scipy and Pillow only."
    ),
}


def validate_cli_short():
    task = {
        "id": "train-cli-short",
        "kind": "cli",
        "message": "Hello, World",
        "key": 7,
        "psnr_min": CLI_SHORT["psnr_min"],
        "images": ["lenna"],
        "seed": 990,
    }
    code = CLI_TEMPLATE.format(delta=CLI_SHORT["delta"], coef=CLI_SHORT["coef"])
    wd = pathlib.Path("/tmp/corpus_check") / "cli_short"
    if wd.exists():
        shutil.rmtree(wd)
    r = grade_cli_task(task, code, wd)
    if not r["ok"]:
        raise SystemExit(f"teacher CLI short fails validation: {r['detail'][:800]}")
    return CLI_SHORT["prompt"], "```python\n" + code + "```"


VALID_CLI_FULL = {"cli_d26_p42"}
VALID_CLI_SKILL_IDS = {0}
VALID_CLI_DEBUG_IDS = set()
VALID_CLI_RULES_IDS = set()


def validate_cli_full(item, idx):
    code = CLI_TEMPLATE.format(delta=item["delta"], coef=item["coef"])
    checks = [
        ("lenna", "Hello, World", 7),
        ("synth-b", "Hello, World", 42),
        ("synth-c", "custom message length 24!!", 99),
        ("lenna", "Extended CLI test: a much longer message that must survive block capacity limits 0123456789!", 2026),
    ]
    first_prompt = None
    for j, (img_name, message, key) in enumerate(checks):
        task = {
            "id": f"train-cli-{item['key']}-{j}",
            "kind": "cli",
            "message": message,
            "key": key,
            "psnr_min": item["psnr_min"],
            "images": [img_name],
            "seed": 950 + idx * 10 + j,
        }
        if first_prompt is None:
            first_prompt = build_prompt(task)
        wd = pathlib.Path("/tmp/corpus_check") / f"{item['key']}-{j}"
        if wd.exists():
            shutil.rmtree(wd)
        r = grade_cli_task(task, code, wd)
        if not r["ok"]:
            raise SystemExit(f"teacher CLI fails validation for {item['key']}: {r['detail'][:800]}")
    return first_prompt, "```python\n" + code + "```"


RULES += [
    (
        "How do you choose DELTA for a watermark task? How is it different for a clean high-PSNR task versus a JPEG/noise robustness task?",
        '''Read the prompt for attacks and the required PSNR, then use this table for a 16-byte payload:

```python
# No attack in the prompt (clean / high-invisibility):
if psnr_min >= 44:
    DELTA = 18          # PSNR ~45 dB
elif psnr_min >= 42:
    DELTA = 22          # PSNR ~43 dB
elif psnr_min >= 40:
    DELTA = 28          # PSNR ~41 dB
else:
    DELTA = 30          # PSNR ~40.5 dB

# Robustness required:
# JPEG q90 or Gaussian sigma 1.0  -> DELTA = 28-30 (keep PSNR >= 40 when asked)
# JPEG q70-85 or sigma 1.5-2.0    -> DELTA = 32-36
# JPEG q60-70 or sigma 2.0-3.0    -> DELTA = 36-40 (PSNR drops to ~38-39 dB)
```

Rules of thumb:
- `PSNR ~= 44.0 + 20*log10(24 / DELTA)` on lenna-like images (DELTA 24 -> ~43 dB,
  30 -> ~41 dB, 34 -> ~40 dB, 40 -> ~38 dB).
- When the prompt lists NO attack, never use DELTA >= 30 for a PSNR >= 41-42 dB task;
  DELTA 30 gives ~40.6 dB and fails the PSNR check.
- When an attack is listed AND PSNR >= 40 is required (e.g. sigma 1.0), DELTA 30-32
  gives PSNR ~40.5-41 dB with plenty of margin on BER; DELTA 40 gives only ~38.5 dB
  and fails PSNR.
- When the attack is strong (JPEG q60-70, sigma 2.5-3), the PSNR threshold is lower
  (36-38 dB); only then pick DELTA 36-40.
- Verify `psnr(img, out) >= psnr_min` before returning/saving and lower DELTA if it fails.''',
    ),
]

DEBUGS += [
    (
        "A candidate on a 16-byte task with Gaussian noise sigma 1.0 and PSNR >= 40 dB passes the noise attack but fails invisibility with psnr=38.45 (needs >= 40). It uses:\n\n```python\nDELTA = 40  # chosen for robustness against sigma=1 noise\nPAYLOAD_BYTES = 16\nCOEF = (2, 1)\n# ... QIM embed / majority-vote extract as usual ...\n```\n\nHow do you fix it?",
        '''DELTA 40 is far more robust than sigma 1.0 noise needs; it costs ~2.5 dB PSNR.
For PSNR >= 40 with a mild attack, lower DELTA to 30-32 (PSNR ~40.5-41.5 dB) and keep the
same QIM + repetition extraction:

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
the prompt threshold before returning; raise or lower DELTA until it clears.''',
    ),
]

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the contents of a file from the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path to the file to read."},
                    "offset": {"type": "integer", "description": "Optional line offset to start reading from."},
                    "limit": {"type": "integer", "description": "Optional maximum number of lines to read."},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write raw contents to a file on the local filesystem, overwriting existing files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path of the file to write."},
                    "content": {"type": "string", "description": "Raw text of the file; source code must have no markdown fences."},
                },
                "required": ["filePath", "content"],
            },
        },
    },
]

TOOL_RULES = [
    (
        "When a write tool is available and the user asks you to create a source file, what should the tool call's content argument contain? Should it include markdown code fences?",
        '''The `content` argument is the exact raw file text. Do not wrap it in markdown fences and do not
add commentary; the tool writes the string to disk verbatim, so fences would end up inside the file.

```python
arguments = {
    "filePath": "./hello.py",
    "content": "print(\\"Hello, World\\")\\n",  # raw file contents, no ``` fences
}
```

The assistant emits it inside `<tool_call>` as JSON:
`{"name": "write", "arguments": {"filePath": "./hello.py", "content": "print(\\"Hello, World\\")\\n"}}`.

Use markdown ``` fences only in normal chat answers when you are not writing a file with a
tool. When you call `write`/`read`, the arguments are raw data (JSON strings), not markdown.''',
    ),
]


def make_tool_examples():
    hello_code = 'print("Hello, World")\n'
    return [
        {
            "tools": TOOL_SCHEMAS,
            "messages": [
                {"role": "user", "content": "Write a Python script at ./hello.py that prints Hello, World."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": {"filePath": "./hello.py", "content": hello_code},
                            },
                        }
                    ],
                },
            ],
        },
        {
            "tools": TOOL_SCHEMAS,
            "messages": [
                {
                    "role": "user",
                    "content": "Write ./primes.py that prints the prime numbers up to 20.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": {
                                    "filePath": "./primes.py",
                                    "content": (
                                        "def primes(n):\n"
                                        "    out = []\n"
                                        "    for x in range(2, n + 1):\n"
                                        "        if all(x % p for p in range(2, int(x ** 0.5) + 1)):\n"
                                        "            out.append(x)\n"
                                        "    return out\n\n"
                                        "print(primes(20))\n"
                                    ),
                                },
                            },
                        }
                    ],
                },
            ],
        },
        {
            "tools": TOOL_SCHEMAS,
            "messages": [
                {"role": "user", "content": "Read ./notes.txt"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": {"filePath": "./notes.txt"},
                            },
                        }
                    ],
                },
            ],
        },
        {
            "tools": TOOL_SCHEMAS,
            "messages": [
                {"role": "user", "content": "What is in ./notes.txt?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": {"filePath": "./notes.txt"},
                            },
                        }
                    ],
                },
                {"role": "tool", "content": "TODO: add CLI tests\n"},
                {"role": "assistant", "content": "The file contains one line: \"TODO: add CLI tests\"."},
            ],
        },
        {
            "tools": TOOL_SCHEMAS,
            "messages": [
                {"role": "user", "content": "Create ./hello.py that prints Hello, World, then tell me when it is done."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": {"filePath": "./hello.py", "content": hello_code},
                            },
                        }
                    ],
                },
                {"role": "tool", "content": "Wrote 22 bytes to ./hello.py"},
                {"role": "assistant", "content": "Created ./hello.py."},
            ],
        },
        {
            "tools": TOOL_SCHEMAS,
            "messages": [
                {"role": "user", "content": "Write ./TODO.txt with two lines: buy milk and call Sam."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": {
                                    "filePath": "./TODO.txt",
                                    "content": "buy milk\ncall Sam\n",
                                },
                            },
                        }
                    ],
                },
            ],
        },
    ]


VALID_TOOL_IDS = {0}

VALID_SKILL_IDS = {2, 12}
VALID_DEBUG_IDS = {1}
VALID_RULES_IDS = {1}


def msg(user, assistant):
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def validate_full(item, idx):
    task = {
        "id": f"train-{item['key']}",
        "payload_bytes": item["payload_bytes"],
        "psnr_min": item["psnr_min"],
        "attacks": item["attacks"],
        "images": item["images"],
        "seed": 900 + idx,
    }
    code = TEMPLATE.format(delta=item["delta"], nbytes=item["payload_bytes"], coef=item["coef"])
    wd = pathlib.Path("/tmp/corpus_check") / item["key"]
    if wd.exists():
        shutil.rmtree(wd)
    r = grade_task(task, code, wd)
    if not r["ok"]:
        raise SystemExit(f"teacher module fails validation for {item['key']}: {r['detail'][:800]}")
    return build_prompt(task), "```python\n" + code + "```"


def main():
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    train, valid = [], []

    for i, item in enumerate(FULL):
        prompt, code = validate_full(item, i)
        rec = msg(prompt, code)
        (valid if item["key"] in VALID_FULL else train).append(rec)
        print(f"validated full  {item['key']}")

    for i, (u, a) in enumerate(SKILLS):
        rec = msg(u, a)
        (valid if i in VALID_SKILL_IDS else train).append(rec)
        print(f"skill {i}")

    for i, (u, a) in enumerate(DEBUGS):
        rec = msg(u, a)
        (valid if i in VALID_DEBUG_IDS else train).append(rec)
        print(f"debug {i}")

    for i, (u, a) in enumerate(RULES):
        rec = msg(u, a)
        (valid if i in VALID_RULES_IDS else train).append(rec)
        print(f"rule {i}")

    for i, item in enumerate(CLI_FULL):
        prompt, code = validate_cli_full(item, i)
        rec = msg(prompt, code)
        (valid if item["key"] in VALID_CLI_FULL else train).append(rec)
        print(f"validated CLI full  {item['key']}")

    for i, (u, a) in enumerate(CLI_SKILLS):
        rec = msg(u, a)
        (valid if i in VALID_CLI_SKILL_IDS else train).append(rec)
        print(f"CLI skill {i}")

    for i, (u, a) in enumerate(CLI_DEBUGS):
        rec = msg(u, a)
        (valid if i in VALID_CLI_DEBUG_IDS else train).append(rec)
        print(f"CLI debug {i}")

    for i, (u, a) in enumerate(CLI_RULES):
        rec = msg(u, a)
        (valid if i in VALID_CLI_RULES_IDS else train).append(rec)
        print(f"CLI rule {i}")

    prompt, code = validate_cli_short()
    train.append(msg(prompt, code))
    print("validated CLI short prompt")

    for i, rec in enumerate(make_tool_examples()):
        (valid if i in VALID_TOOL_IDS else train).append(rec)
        print(f"tool example {i}")

    for i, (u, a) in enumerate(TOOL_RULES):
        train.append(msg(u, a))
        print(f"tool rule {i}")

    for name, rows in (("train.jsonl", train), ("valid.jsonl", valid)):
        with (out / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {out / name}: {len(rows)} examples")


if __name__ == "__main__":
    main()
