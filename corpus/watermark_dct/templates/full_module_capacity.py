import numpy as np
from scipy.fft import dctn, idctn

DELTA = __DELTA__
PAYLOAD_BYTES = __PAYLOAD_BYTES__
N_BITS = PAYLOAD_BYTES * 8
COEF = __COEF__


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


def _check_capacity(n_blocks):
    if N_BITS > n_blocks:
        raise ValueError(
            f"payload needs {N_BITS} bits but image has only {n_blocks} 8x8 blocks"
        )


def embed(img, payload, key):
    img = np.asarray(img)
    h, w = img.shape[:2]
    y = _luma(img)
    blocks = dctn(_to_blocks(y), axes=(-2, -1), norm="ortho")
    _check_capacity(blocks.shape[0])
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError(f"expected {PAYLOAD_BYTES} payload bytes")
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
    _check_capacity(blocks.shape[0])
    order = _order(blocks.shape[0], key)
    parity = (np.rint(blocks[:, COEF[0], COEF[1]] / DELTA).astype(np.int64)) & 1
    bits = np.zeros(N_BITS, dtype=np.uint8)
    for j in range(N_BITS):
        sel = order[j::N_BITS]
        bits[j] = 1 if parity[sel].sum() * 2 > len(sel) else 0
    return np.packbits(bits).tobytes()
