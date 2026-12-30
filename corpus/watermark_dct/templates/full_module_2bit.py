import numpy as np
from scipy.fft import dctn, idctn

DELTA = __DELTA__
PAYLOAD_BYTES = __PAYLOAD_BYTES__
N_BITS = PAYLOAD_BYTES * 8
COEFS = __COEF__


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


def _slots(n_blocks, key):
    if N_BITS > 2 * n_blocks:
        raise ValueError("payload too large for image capacity")
    order = np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n_blocks)
    p = np.arange(n_blocks)
    return order, (2 * p) % N_BITS, (2 * p + 1) % N_BITS


def _qim(coef, bit):
    t = coef / DELTA
    k = 2.0 * np.round((t - bit) / 2.0) + bit
    return k * DELTA


def embed(img, payload, key):
    img = np.asarray(img)
    h, w = img.shape[:2]
    y = _luma(img)
    blocks = dctn(_to_blocks(y), axes=(-2, -1), norm="ortho")
    bits = np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8))
    if len(bits) != N_BITS:
        raise ValueError("payload length mismatch")
    order, slot0, slot1 = _slots(blocks.shape[0], key)
    for coef, slot in ((COEFS[0], slot0), (COEFS[1], slot1)):
        blocks[order, coef[0], coef[1]] = _qim(
            blocks[order, coef[0], coef[1]], bits[slot]
        )
    y_new = _from_blocks(idctn(blocks, axes=(-2, -1), norm="ortho"), h, w)
    out = img.astype(np.float64) + (y_new - y)[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def extract(img, key):
    img = np.asarray(img)
    blocks = dctn(_to_blocks(_luma(img)), axes=(-2, -1), norm="ortho")
    order, slot0, slot1 = _slots(blocks.shape[0], key)
    votes = np.zeros(N_BITS, dtype=np.int64)
    counts = np.zeros(N_BITS, dtype=np.int64)
    for coef, slot in ((COEFS[0], slot0), (COEFS[1], slot1)):
        parity = np.rint(blocks[order, coef[0], coef[1]] / DELTA).astype(np.int64) & 1
        np.add.at(votes, slot, parity)
        np.add.at(counts, slot, 1)
    bits = (votes * 2 > counts).astype(np.uint8)
    return np.packbits(bits).tobytes()
