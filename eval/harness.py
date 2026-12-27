import ast
import hashlib
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WORKER = Path(__file__).resolve().parent / "worker.py"
CLI_RUNNER = Path(__file__).resolve().parent / "cli_runner.py"
BANNED_IMPORTS = {"cv2", "skimage", "imageio", "matplotlib", "torch", "tensorflow", "jax"}
LENNA = Path("/tmp/lenna.png")


def lenna_rgb():
    arr = np.asarray(Image.open(LENNA).convert("RGB"), dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    y0, x0 = (h - h8) // 2, (w - w8) // 2
    return arr[y0 : y0 + h8, x0 : x0 + w8]


def synth_image(name, seed):
    rng = np.random.default_rng(seed)
    if name == "synth-a":
        h, w = 128, 128
    elif name == "synth-b":
        h, w = 96, 96
    else:
        h, w = 128, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 128 + 70 * (yy / h - 0.5) + 50 * np.sin(xx / 9.0 + rng.uniform(0, 6))
    tex = 25 * rng.normal(size=(h, w)).astype(np.float32)
    if name == "synth-b":
        base = 128 + 60 * np.sign(np.sin(xx / 6.0) * np.sin(yy / 6.0))
    tex = np.clip(tex, -40, 40)
    chans = []
    for c in range(3):
        gain = [1.0, 0.85, 0.7][c]
        ch = np.clip(base * gain + 20 * c + tex * rng.uniform(0.5, 1.0), 0, 255)
        chans.append(ch.astype(np.uint8))
    return np.stack(chans, axis=-1)


def load_image(name, seed):
    if name == "lenna":
        return lenna_rgb()
    return synth_image(name, seed)


def psnr(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def bit_error_rate(a, b):
    if len(a) == 0 and len(b) == 0:
        return 0.0
    arr_a = np.unpackbits(np.frombuffer(a, dtype=np.uint8))
    arr_b = np.unpackbits(np.frombuffer(b, dtype=np.uint8))
    n = max(len(arr_a), len(arr_b))
    if n == 0:
        return 0.0
    return float(np.count_nonzero(arr_a != arr_b) / n)


def apply_attack(img, attack, seed):
    if attack["kind"] == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=attack["quality"])
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    if attack["kind"] == "gauss":
        rng = np.random.default_rng(seed)
        noisy = img.astype(np.float32) + rng.normal(0.0, attack["sigma"], img.shape)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    raise ValueError(attack)


def run_worker(module_dir, mode, img, key, payload=None, timeout=120):
    work = Path(module_dir).parent
    tag = f"{mode}-{abs(hash((mode, key, img.shape, len(payload) if payload else -1))) % 10**8}"
    img_path = work / f"{tag}.npy"
    out_path = work / f"{tag}.out.npy" if mode == "embed" else work / f"{tag}.out"
    np.save(img_path, img)
    cmd = [
        sys.executable,
        str(WORKER),
        "--module-dir",
        str(module_dir),
        "--mode",
        mode,
        "--img",
        str(img_path),
        "--key",
        str(key),
        "--out",
        str(out_path),
    ]
    if payload is not None:
        payload_path = work / f"{tag}.bin"
        payload_path.write_bytes(payload)
        cmd += ["--payload", str(payload_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "").strip().splitlines()
        raise RuntimeError("\n".join(err[-4:]) if err else "worker failed")
    if mode == "embed":
        return np.load(out_path)
    return out_path.read_bytes()


class Grade:
    def __init__(self):
        self.checks = []

    def check(self, name, ok, detail=""):
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return ok

    @property
    def ok(self):
        return bool(self.checks) and all(c["ok"] for c in self.checks)

    @property
    def score(self):
        if not self.checks:
            return 0.0
        return round(sum(1 for c in self.checks if c["ok"]) / len(self.checks), 3)


def _embed_and_grade(g, module_dir, tag, img, payload, key, task, attack_seed):
    try:
        wm = run_worker(module_dir, "embed", img, key, payload)
    except Exception as e:
        g.check(f"{tag}:embed", False, str(e))
        return
    if not isinstance(wm, np.ndarray) or wm.shape != img.shape or wm.dtype != np.uint8:
        g.check(
            f"{tag}:shape",
            False,
            f"got shape={getattr(wm, 'shape', None)} dtype={getattr(wm, 'dtype', None)}",
        )
        return
    p = psnr(img, wm)
    g.check(f"{tag}:psnr>={task['psnr_min']:.0f}", p >= task["psnr_min"], f"psnr={p:.2f}")

    try:
        got = run_worker(module_dir, "extract", wm, key)
    except Exception as e:
        g.check(f"{tag}:clean-extract", False, str(e))
        got = None
    if got is not None:
        g.check(
            f"{tag}:clean-exact",
            got == payload,
            f"ber={bit_error_rate(got, payload):.3f} len={len(got)}",
        )

    for a in task.get("attacks", []):
        try:
            attacked = apply_attack(wm, a, attack_seed)
            got_a = run_worker(module_dir, "extract", attacked, key)
            ber = bit_error_rate(got_a, payload)
            ok = len(got_a) == len(payload) and ber <= a["ber"]
            g.check(
                f"{tag}:{a['kind']}{a.get('quality', a.get('sigma', ''))}",
                ok,
                f"ber={ber:.3f} (max {a['ber']:.2f})",
            )
        except Exception as e:
            g.check(f"{tag}:{a['kind']}-extract", False, str(e))


def grade_task(task, code, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    module_dir = workdir / "module"
    module_dir.mkdir(exist_ok=True)
    (module_dir / "watermark.py").write_text(code)
    (workdir / "candidate.py").write_text(code)

    g = Grade()
    rng = np.random.default_rng(task["seed"])
    n = task["payload_bytes"]

    for idx, img_name in enumerate(task["images"]):
        img = load_image(img_name, task["seed"] + idx)
        if task.get("special") == "keyed":
            for k_i in range(2):
                payload = rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
                key = int(rng.integers(1, 2**31 - 1))
                tag = f"{img_name}-k{k_i}"
                _embed_and_grade(
                    g, module_dir, tag, img, payload, key, task, task["seed"] + 10 + k_i
                )
            continue
        payload = rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
        key = int(rng.integers(1, 2**31 - 1))
        _embed_and_grade(
            g, module_dir, img_name, img, payload, key, task, task["seed"] + 10 + idx
        )

    passed = sum(1 for c in g.checks if c["ok"])
    total = len(g.checks)
    return {
        "id": task["id"],
        "ok": g.ok,
        "score": g.score,
        "checks_passed": passed,
        "checks_total": total,
        "checks": g.checks,
        "detail": "; ".join(
            f"{c['name']}:{'ok' if c['ok'] else 'FAIL'}"
            + (f" ({c['detail']})" if not c["ok"] and c["detail"] else "")
            for c in g.checks
        ),
    }


def _banned_imports(code):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in BANNED_IMPORTS:
                    found.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in BANNED_IMPORTS:
                found.add(node.module.split(".")[0])
    return sorted(found)


def _run_cli(script, args, cwd, timeout=180):
    return subprocess.run(
        [sys.executable, str(CLI_RUNNER), str(script)] + args,
        cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
    )


def grade_cli_task(task, code, workdir):
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    script = workdir / "watermark.py"
    script.write_text(code)
    (workdir / "candidate.py").write_text(code)

    g = Grade()
    banned = _banned_imports(code)
    g.check("libs:no-banned-imports", not banned, f"banned={banned}" if banned else "numpy/scipy/Pillow allowed")

    msg = task["message"]
    key = int(task["key"])
    for idx, img_name in enumerate(task["images"]):
        img = load_image(img_name, task["seed"] + idx)
        in_path = workdir / f"{img_name}.in.png"
        out_path = workdir / f"{img_name}.out.png"
        Image.fromarray(img).save(in_path, format="PNG")
        before = hashlib.sha256(in_path.read_bytes()).hexdigest()

        try:
            r = _run_cli(script, [
                "embed", "--input", str(in_path), "--output", str(out_path),
                "--message", msg, "--key", str(key),
            ], workdir)
        except Exception as e:
            g.check(f"{img_name}:embed", False, f"{type(e).__name__}: {e}")
            continue
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "").strip().splitlines()
            g.check(f"{img_name}:embed", False, "exit=%d: %s" % (r.returncode, "\n".join(tail[-4:])))
            continue
        g.check(f"{img_name}:embed", True, "exit=0")
        g.check(
            f"{img_name}:input-untouched",
            hashlib.sha256(in_path.read_bytes()).hexdigest() == before,
            "input file changed",
        )
        if not out_path.exists():
            g.check(f"{img_name}:output-exists", False, "no output file written")
            continue
        g.check(f"{img_name}:output-exists", True, out_path.name)
        try:
            im = Image.open(out_path)
            fmt = im.format
            im.load()
            wm = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        except Exception as e:
            g.check(f"{img_name}:valid-image", False, f"{type(e).__name__}: {e}")
            continue
        g.check(f"{img_name}:valid-image", fmt == "PNG", f"format={fmt}")
        if wm.shape != img.shape:
            g.check(f"{img_name}:shape", False, f"output shape={wm.shape} input={img.shape}")
            continue
        g.check(f"{img_name}:shape", True, str(wm.shape))
        p = psnr(img, wm)
        g.check(f"{img_name}:psnr>={task['psnr_min']:.0f}", p >= task["psnr_min"], f"psnr={p:.2f}")

        try:
            rx = _run_cli(script, [
                "extract", "--input", str(out_path), "--key", str(key),
            ], workdir)
        except Exception as e:
            g.check(f"{img_name}:extract", False, f"{type(e).__name__}: {e}")
            continue
        if rx.returncode != 0:
            tail = (rx.stderr or rx.stdout or "").strip().splitlines()
            g.check(f"{img_name}:extract", False, "exit=%d: %s" % (rx.returncode, "\n".join(tail[-4:])))
            continue
        got = rx.stdout.strip()
        g.check(f"{img_name}:extract-exact", got == msg, f"got={got[:80]!r} want={msg!r}")

    passed = sum(1 for c in g.checks if c["ok"])
    total = len(g.checks)
    return {
        "id": task["id"],
        "ok": g.ok,
        "score": g.score,
        "checks_passed": passed,
        "checks_total": total,
        "checks": g.checks,
        "detail": "; ".join(
            f"{c['name']}:{'ok' if c['ok'] else 'FAIL'}"
            + (f" ({c['detail']})" if not c["ok"] and c["detail"] else "")
            for c in g.checks
        ),
    }
