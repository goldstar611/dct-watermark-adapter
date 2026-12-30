import argparse,os
import numpy as np
from PIL import Image
from scipy.fft import dctn,idctn

DELTA = __DELTA__
COEF = __COEF__


def _luma(a):
    if a.ndim == 2:
        return a.astype(np.float64)
    return 0.299*a[...,0] + 0.587*a[...,1] + 0.114*a[...,2]


def _blocks(y):
    h,w = y.shape
    b = y.reshape(h//8,8,w//8,8).transpose(0,2,1,3)
    return dctn(b.reshape(-1,8,8),axes=(-2,-1),norm="ortho")


def _unblocks(b,h,w):
    y = idctn(b,axes=(-2,-1),norm="ortho")
    return y.reshape(h//8,w//8,8,8).transpose(0,2,1,3).reshape(h,w)


def _order(n,key):
    return np.random.default_rng(int(key) & 0xFFFFFFFF).permutation(n)


def _put(b,s,bit):
    t = b[s,COEF[0],COEF[1]]/DELTA
    b[s,COEF[0],COEF[1]] = (2.0*np.round((t - bit)/2.0) + bit)*DELTA


def _get(par,s):
    return 1 if par[s].sum()*2 > len(s) else 0


def embed(pin,pout,message,key):
    if os.path.abspath(pin) == os.path.abspath(pout):
        raise ValueError("same path")
    with Image.open(pin) as im:
        img = np.asarray(im,np.uint8)
    h,w = img.shape[:2]
    h8,w8 = (h//8)*8,(w//8)*8
    n = (h8//8)*(w8//8)
    cap = (n - 16)//8
    if cap < 1:
        raise ValueError("image too small")
    raw = message.encode()
    if len(raw) > cap:
        raise ValueError("message too long")
    y = _luma(img)
    b = _blocks(y[:h8,:w8])
    order = _order(n,key)
    hdr = np.unpackbits(np.frombuffer(len(raw).to_bytes(2,"big"),np.uint8))
    for j in range(16):
        _put(b,order[j],hdr[j])
    ro = order[16:]
    mb = np.unpackbits(np.frombuffer(raw,np.uint8))
    for j in range(mb.size):
        _put(b,ro[j::mb.size],mb[j])
    y2 = y.copy()
    y2[:h8,:w8] = _unblocks(b,h8,w8)
    out = img.astype(np.float64)
    if img.ndim == 2:
        out += y2 - y
    else:
        out[...,:3] += (y2 - y)[...,None]
    Image.fromarray(np.clip(np.rint(out),0,255).astype(np.uint8)).save(pout,"PNG")


def extract(pin,key):
    with Image.open(pin) as im:
        img = np.asarray(im,np.uint8)
    h8,w8 = (img.shape[0]//8)*8,(img.shape[1]//8)*8
    n = (h8//8)*(w8//8)
    cap = (n - 16)//8
    if cap < 1:
        raise ValueError("image too small")
    b = _blocks(_luma(img)[:h8,:w8])
    order = _order(n,key)
    par = np.rint(b[:,COEF[0],COEF[1]]/DELTA).astype(np.int64) & 1
    ln = int.from_bytes(np.packbits(par[order[:16]]).tobytes(),"big")
    if ln < 1 or ln > cap:
        raise ValueError("corrupt")
    ro = order[16:]
    k = 8*ln
    mbits = np.array([_get(par,ro[j::k]) for j in range(k)],np.uint8)
    return np.packbits(mbits).tobytes().decode()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd",required=True)
    for n in "embed extract".split():
        p = sub.add_parser(n)
        p.add_argument("--input",required=True)
        p.add_argument("--key",type=int,default=0)
        if n == "embed":
            p.add_argument("--output",required=True)
            p.add_argument("--message",required=True)
    a = ap.parse_args()
    if a.cmd == "embed":
        embed(a.input,a.output,a.message,a.key)
    else:
        print(extract(a.input,a.key))


if __name__ == "__main__":
    main()
