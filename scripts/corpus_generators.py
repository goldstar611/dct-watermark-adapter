import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hashlib

import numpy as np
from PIL import Image

from eval.harness import _run_cli, grade_cli_task, grade_task, psnr
from eval.tasks import build_prompt

CHECK_DIR = pathlib.Path("/tmp/corpus_check")

CLI_FULL_CHECKS = [
    ("lenna", "Hello, World", 7),
    ("synth-b", "Hello, World", 42),
    ("synth-c", "custom message length 24!!", 99),
    ("lenna", "Extended CLI test: a much longer message that must survive block capacity limits 0123456789!", 2026),
]

EXTRA_CLI_CASES = [
    ("L", 101, 103, "gray café", 7),
    ("RGBA", 130, 99, "RGBA café", 12345),
    ("RGB", 101, 107, 'q "x"\nline', 0),
]


def render_full_module(template_text, params):
    code = (
        template_text.replace("__DELTA__", str(params["delta"]))
        .replace("__PAYLOAD_BYTES__", str(params["payload_bytes"]))
        .replace("__COEF__", str(tuple(params["coef"])))
    )
    for token in ("__DELTA__", "__PAYLOAD_BYTES__", "__COEF__"):
        if token in code:
            raise SystemExit(f"unresolved template token {token}")
    return code


def render_cli_module(template_text, params):
    code = (
        template_text.replace("__DELTA__", str(params["delta"]))
        .replace("__COEF__", str(tuple(params["coef"])))
    )
    for token in ("__DELTA__", "__COEF__"):
        if token in code:
            raise SystemExit(f"unresolved template token {token}")
    return code


def _reset_workdir(path):
    if path.exists():
        shutil.rmtree(path)
    return path


def validate_full(item, template_text):
    params = item["params"]
    task = {
        "id": f"train-{params['key']}",
        "payload_bytes": params["payload_bytes"],
        "psnr_min": params["psnr_min"],
        "attacks": params["attacks"],
        "images": params["images"],
        "seed": params["seed"],
    }
    code = render_full_module(template_text, params)
    wd = _reset_workdir(CHECK_DIR / params["key"])
    r = grade_task(task, code, wd)
    if not r["ok"]:
        raise SystemExit(f"teacher module fails validation for {params['key']}: {r['detail'][:800]}")
    return build_prompt(task), "```python\n" + code + "```"


def _extra_cli_image(mode, h, w, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = 120 + 50 * np.sin(xx / 7.0) + 35 * np.cos(yy / 9.0) + rng.normal(0, 10, (h, w))
    base = np.clip(base, 0, 255)
    if mode == "L":
        return base.astype(np.uint8)
    r = np.clip(base + 15 * rng.normal(0, 1, (h, w)), 0, 255)
    g = np.clip(base * 0.9 + 20 * rng.normal(0, 1, (h, w)), 0, 255)
    b = np.clip(base * 0.8 + 25 * rng.normal(0, 1, (h, w)), 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    if mode == "RGB":
        return rgb
    a = np.clip(180 + 40 * np.sin(xx / 11.0) + 10 * rng.normal(0, 1, (h, w)), 0, 255)
    return np.dstack([rgb, a.astype(np.uint8)])


def validate_cli_extra(code, params):
    workdir = _reset_workdir(CHECK_DIR / f"{params['key']}-extra")
    workdir.mkdir(parents=True, exist_ok=True)
    script = workdir / "watermark.py"
    script.write_text(code)
    for idx, (mode, h, w, msg, key) in enumerate(EXTRA_CLI_CASES):
        arr = _extra_cli_image(mode, h, w, params["seed_base"] + 100 + idx)
        in_path = workdir / f"extra{idx}.in.png"
        out_path = workdir / f"extra{idx}.out.png"
        Image.fromarray(arr).save(in_path, format="PNG")
        before = hashlib.sha256(in_path.read_bytes()).hexdigest()
        r = _run_cli(
            script,
            [
                "embed",
                "--input",
                str(in_path),
                "--output",
                str(out_path),
                "--message",
                msg,
                "--key",
                str(key),
            ],
            workdir,
        )
        tag = f"extra {params['key']} {mode}"
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "").strip().splitlines()
            raise SystemExit(f"{tag}: embed failed: {' | '.join(tail[-4:])}")
        if hashlib.sha256(in_path.read_bytes()).hexdigest() != before:
            raise SystemExit(f"{tag}: input file changed")
        if not out_path.exists():
            raise SystemExit(f"{tag}: no output written")
        with Image.open(out_path) as im:
            fmt = im.format
            out_mode = im.mode
            size = im.size
            im.load()
            out_arr = np.asarray(im, dtype=np.uint8).copy()
        if fmt != "PNG":
            raise SystemExit(f"{tag}: output format {fmt}")
        if size != (w, h):
            raise SystemExit(f"{tag}: output size {size} != {(w, h)}")
        if out_mode != mode:
            raise SystemExit(f"{tag}: output mode {out_mode} != {mode}")
        if mode == "RGBA" and not np.array_equal(out_arr[..., 3], arr[..., 3]):
            raise SystemExit(f"{tag}: alpha channel changed")
        with Image.open(in_path) as im:
            orig_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(out_path) as im:
            out_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        p = psnr(orig_rgb, out_rgb)
        if p < params["psnr_min"]:
            raise SystemExit(f"{tag}: psnr {p:.2f} < {params['psnr_min']}")
        rx = _run_cli(
            script,
            ["extract", "--input", str(out_path), "--key", str(key)],
            workdir,
        )
        if rx.returncode != 0:
            tail = (rx.stderr or rx.stdout or "").strip().splitlines()
            raise SystemExit(f"{tag}: extract failed: {' | '.join(tail[-4:])}")
        if rx.stdout.strip() != msg:
            raise SystemExit(f"{tag}: extract stdout {rx.stdout!r} != {msg!r}")


def validate_cli_full(item, template_text):
    params = item["params"]
    code = render_cli_module(template_text, params)
    first_prompt = None
    for j, (img_name, message, key) in enumerate(CLI_FULL_CHECKS):
        task = {
            "id": f"train-cli-{params['key']}-{j}",
            "kind": "cli",
            "message": message,
            "key": key,
            "psnr_min": params["psnr_min"],
            "images": [img_name],
            "seed": params["seed_base"] + j,
        }
        if first_prompt is None:
            first_prompt = build_prompt(task)
        wd = _reset_workdir(CHECK_DIR / f"{params['key']}-{j}")
        r = grade_cli_task(task, code, wd)
        if not r["ok"]:
            raise SystemExit(f"teacher CLI fails validation for {params['key']}: {r['detail'][:800]}")
    if params.get("extra_checks"):
        validate_cli_extra(code, params)
    return first_prompt, "```python\n" + code + "```"


def validate_cli_short(item, template_text):
    params = item["params"]
    task = {
        "id": "train-cli-short",
        "kind": "cli",
        "message": "Hello, World",
        "key": 7,
        "psnr_min": params["psnr_min"],
        "images": ["lenna"],
        "seed": 990,
    }
    code = render_cli_module(template_text, params)
    wd = _reset_workdir(CHECK_DIR / "cli_short")
    r = grade_cli_task(task, code, wd)
    if not r["ok"]:
        raise SystemExit(f"teacher CLI short fails validation: {r['detail'][:800]}")
    return params["prompt"], "```python\n" + code + "```"
