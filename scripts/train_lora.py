import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.runlog import RunLog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--data", default="data")
    ap.add_argument("--config", default="configs/lora.yaml")
    ap.add_argument("--adapter-path", default="lora/iter1")
    ap.add_argument("--iters", type=int, default=0)
    ap.add_argument("--tag", default="train1")
    args = ap.parse_args()

    cfg_text = (ROOT / args.config).read_text()

    def cfg_int(name, default):
        m = re.search(rf"^{name}:\s*(-?\d+)", cfg_text, re.M)
        return int(m.group(1)) if m else default

    iters = args.iters or cfg_int("iters", 400)
    spr = cfg_int("steps_per_report", 10)
    spe = cfg_int("steps_per_eval", 200)
    val_batches = cfg_int("val_batches", 25)
    train_reports = len({*range(spr, iters, spr), iters})
    val_reports = len({1, *range(spe, iters, spe), iters}) if val_batches != 0 else 0
    total_events = train_reports + val_reports

    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", args.model,
        "--train",
        "--data", str(ROOT / args.data),
        "--config", str(ROOT / args.config),
        "--adapter-path", str(ROOT / args.adapter_path),
    ]
    if args.iters:
        cmd += ["--iters", str(args.iters)]

    log = RunLog(stage="train")
    snap = log.dir / "corpus"
    snap.mkdir(exist_ok=True)
    corpus_info = {}
    for name in ("train.jsonl", "valid.jsonl"):
        src = ROOT / args.data / name
        if src.exists():
            shutil.copy2(src, snap / name)
            lines = [l for l in src.read_text().splitlines() if l.strip()]
            corpus_info[name] = {
                "examples": len(lines),
                "sha256": hashlib.sha256(src.read_bytes()).hexdigest()[:16],
            }
    shutil.copy2(ROOT / args.config, log.dir / "lora_config.yaml")

    log.set_status(
        total=total_events, done=0, iters=iters, started_at=log.now(), tag=args.tag,
        adapter=args.adapter_path, corpus=corpus_info,
        message=f"Starting LoRA training: {iters} iters, adapter -> {args.adapter_path}",
    )
    log.note(
        f"Corpus snapshot saved to runs/{log.id}/corpus: "
        + ", ".join(f"{k} {v['examples']} ex sha {v['sha256']}" for k, v in corpus_info.items())
        + f"; config copied to runs/{log.id}/lora_config.yaml."
    )
    log.note(
        f"Training `{args.tag}`: QLoRA (rank 8, 16 layers) on {args.data} for {iters} iters. "
        f"Feed progress counts reports, not iterations: {total_events} events = "
        f"{train_reports} train (every {spr} iters) + {val_reports} val (every {spe} iters + iter 1/final)."
    )
    events_logged = 0

    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["NO_COLOR"] = "1"
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    )
    ansi = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
    train_re = re.compile(r"^\s*(\d+)\s+([\d.]+)\s+[▼▲]\s+([\d,]+)\s+([\d.]+k)\s*$")
    val_re = re.compile(r"^\s*(\d+)\s+val\s+([\d.]+)\s+([\d.]+)s\s*$")
    last_val = None
    for line in proc.stdout:
        line = ansi.sub("", line).rstrip()
        m = train_re.match(line)
        if m:
            it, loss = int(m.group(1)), float(m.group(2))
            log.event(
                stage="train", item_id=f"iter {it}", ok=True, score=loss,
                ms=(time.time() - t0) * 1000,
                output=f"train loss {loss:.3f}  {m.group(3)} tok/s  {m.group(4)} tokens",
            )
            events_logged += 1
            log.set_status(
                done=events_logged,
                message=f"iter {it}/{iters}  train loss {loss:.3f}"
                + (f"  val loss {last_val:.3f}" if last_val is not None else ""),
            )
            continue
        m = val_re.match(line)
        if m:
            it, loss = int(m.group(1)), float(m.group(2))
            last_val = loss
            log.event(
                stage="val", item_id=f"iter {it}", ok=True, score=loss,
                ms=(time.time() - t0) * 1000,
                output=f"val loss {loss:.3f}",
            )
            events_logged += 1
            log.set_status(done=events_logged)
            log.note(f"iter {it}: val loss {loss:.3f} ({time.time()-t0:.0f}s elapsed)")
            continue
        if "Traceback" in line or "Error" in line or "error" in line:
            log.note(f"training output: {line[:300]}")
    proc.wait()
    elapsed = time.time() - t0
    if proc.returncode == 0:
        log.set_status(
            stage="done", done=total_events, total=total_events,
            message=f"Training complete in {elapsed:.0f}s; adapter at {args.adapter_path}",
        )
        log.note(
            f"Training finished in {elapsed:.0f}s. Next: eval with --adapter-path {args.adapter_path}."
        )
    else:
        log.set_status(stage="failed", message=f"mlx_lm.lora exited with {proc.returncode}")
        log.note(f"Training process failed with exit code {proc.returncode}; see logs/train.log.")
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
