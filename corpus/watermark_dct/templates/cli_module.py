import argparse
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

DELTA = __DELTA__
COEF = __COEF__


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
        raise ValueError(f"message too long: {len(msg)} > {cap} bytes")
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
