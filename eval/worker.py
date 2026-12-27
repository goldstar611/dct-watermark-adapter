import argparse
import importlib
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module-dir", required=True)
    ap.add_argument("--mode", choices=["embed", "extract"], required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--key", type=int, required=True)
    ap.add_argument("--payload")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.module_dir).resolve()))
    watermark = importlib.import_module("watermark")

    img = np.load(args.img)
    if args.mode == "embed":
        payload = Path(args.payload).read_bytes()
        out = watermark.embed(img.copy(), payload, args.key)
        out = np.asarray(out)
        np.save(args.out, out)
    else:
        out = watermark.extract(img.copy(), args.key)
        if not isinstance(out, (bytes, bytearray)):
            raise TypeError(f"extract returned {type(out).__name__}, expected bytes")
        Path(args.out).write_bytes(bytes(out))


if __name__ == "__main__":
    main()
