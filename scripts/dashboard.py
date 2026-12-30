import argparse
import json
import pathlib
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from runlog import RUNS

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "static" / "dashboard.html"


def read_json(p, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def list_runs():
    if not RUNS.is_dir():
        return []
    runs = []
    for d in RUNS.iterdir():
        if not d.is_dir():
            continue
        sp = d / "status.json"
        ep = d / "progress.jsonl"
        if not sp.exists() and not ep.exists():
            continue
        mtime = max(p.stat().st_mtime for p in (sp, ep) if p.exists())
        status = read_json(sp, {}) or {}
        runs.append(
            {
                "id": d.name,
                "mtime": mtime,
                "stage": status.get("stage"),
                "updated_at": status.get("updated_at"),
                "age": round(time.time() - mtime, 1),
            }
        )
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


def load_run(run_id):
    d = RUNS / run_id
    status = read_json(d / "status.json", {}) or {}
    events = []
    ep = d / "progress.jsonl"
    if ep.exists():
        for line in ep.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    notes = ""
    np = d / "notes.md"
    if np.exists():
        notes = np.read_text()
    passed = sum(1 for e in events if e.get("ok") is True)
    failed = sum(1 for e in events if e.get("ok") is False or e.get("error"))
    return {
        "id": run_id,
        "status": status,
        "notes": notes,
        "events": events[-400:],
        "summary": {
            "done": len(events),
            "passed": passed,
            "failed": failed,
        },
    }


def _format_tool_call(tc):
    fn = tc.get("function") or {}
    name = fn.get("name", "?")
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    return f"[tool call] {name}: {json.dumps(args, ensure_ascii=False)}"


def _format_assistant_turn(msg):
    parts = []
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content)
    for tc in msg.get("tool_calls") or []:
        parts.append(_format_tool_call(tc))
    return "\n\n".join(parts)


def _read_corpus_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                msgs = json.loads(line)["messages"]
                user = next((m.get("content") or "" for m in msgs if m.get("role") == "user"), "")
                assistant_parts = []
                for m in msgs:
                    role = m.get("role")
                    if role == "assistant":
                        text = _format_assistant_turn(m)
                        if text:
                            assistant_parts.append(text)
                    elif role == "tool":
                        assistant_parts.append(f"[tool result]\n{m.get('content') or ''}")
                rows.append({"user": user, "assistant": "\n\n".join(assistant_parts)})
            except Exception:
                pass
    return rows


def _ex_key(ex):
    return ex["user"] + "\x00" + ex["assistant"]


def _corpus_rows(path):
    rows = _read_corpus_jsonl(path)
    return rows


def build_corpus_payload():
    snapshot_runs = []
    if RUNS.is_dir():
        for d in sorted(RUNS.iterdir()):
            if not d.is_dir():
                continue
            if (d / "corpus").is_dir():
                st = read_json(d / "status.json", {}) or {}
                snapshot_runs.append({
                    "kind": "snapshot",
                    "run": d.name,
                    "label": st.get("tag") or d.name,
                    "adapter": st.get("adapter", ""),
                    "when": st.get("started_at") or st.get("updated_at") or "",
                    "train": _read_corpus_jsonl(d / "corpus" / "train.jsonl"),
                    "valid": _read_corpus_jsonl(d / "corpus" / "valid.jsonl"),
                    "note": "",
                })
            elif not (d / "results.json").exists():
                st = read_json(d / "status.json", {}) or {}
                if st.get("adapter"):
                    snapshot_runs.append({
                        "kind": "missing",
                        "run": d.name,
                        "label": st.get("tag") or d.name,
                        "adapter": st.get("adapter", ""),
                        "when": st.get("started_at") or st.get("updated_at") or "",
                        "train": [],
                        "valid": [],
                        "note": "corpus snapshot not archived for this iteration"
                                + (f" ({st.get('corpus')})" if isinstance(st.get("corpus"), str) else ""),
                    })
    snapshot_runs.sort(key=lambda g: g["run"])

    cur_train = _corpus_rows(ROOT / "data" / "train.jsonl")
    cur_valid = _corpus_rows(ROOT / "data" / "valid.jsonl")
    latest_keys = None
    if snapshot_runs:
        last = snapshot_runs[-1]
        if last["kind"] == "snapshot":
            latest_keys = {_ex_key(e) for e in last["train"] + last["valid"]}
    if latest_keys is None or {_ex_key(e) for e in cur_train + cur_valid} != latest_keys:
        snapshot_runs.append({
            "kind": "current",
            "run": "",
            "label": "current data/",
            "adapter": "",
            "when": "",
            "train": cur_train,
            "valid": cur_valid,
            "note": "next iteration (not trained yet)" if latest_keys is not None else "",
        })

    groups = []
    prev_keys = set()
    prev_label = None
    for g in snapshot_runs:
        train, valid = [], []
        for i, ex in enumerate(g["train"]):
            row = dict(ex, split="train", i=i, is_new=_ex_key(ex) not in prev_keys)
            train.append(row)
        for i, ex in enumerate(g["valid"]):
            row = dict(ex, split="valid", i=i, is_new=_ex_key(ex) not in prev_keys)
            valid.append(row)
        added = sum(1 for e in train + valid if e["is_new"]) if g["kind"] == "snapshot" else len(train) + len(valid)
        groups.append({
            "label": g["label"],
            "kind": g["kind"],
            "run": g["run"],
            "adapter": g["adapter"],
            "when": g["when"],
            "note": g["note"],
            "compared_to": prev_label if g["kind"] == "snapshot" else None,
            "total_train": len(train),
            "total_valid": len(valid),
            "added": added,
            "train": train,
            "valid": valid,
        })
        if g["kind"] == "snapshot" and (g["train"] or g["valid"]):
            prev_keys = {_ex_key(e) for e in g["train"] + g["valid"]}
            prev_label = g["label"]

    groups.reverse()
    return {
        "iterations": groups,
        "train": [{"user": e["user"], "assistant": e["assistant"]} for e in cur_train],
        "valid": [{"user": e["user"], "assistant": e["assistant"]} for e in cur_valid],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_body(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/" or u.path == "/index.html":
            try:
                self.send_body(PAGE.read_bytes(), "text/html; charset=utf-8")
            except FileNotFoundError:
                self.send_error(404, "dashboard.html missing")
            return
        if u.path.startswith("/static/"):
            base = (ROOT / "static").resolve()
            p = (ROOT / u.path.lstrip("/")).resolve()
            if p.is_file() and str(p).startswith(str(base)):
                ctype = {".png": "image/png", ".jpg": "image/jpeg", ".html": "text/html; charset=utf-8"}.get(
                    p.suffix.lower(), "application/octet-stream"
                )
                self.send_body(p.read_bytes(), ctype)
            else:
                self.send_error(404)
            return
        if u.path == "/api/corpus":
            body = json.dumps(build_corpus_payload(), ensure_ascii=False).encode()
            self.send_body(body, "application/json; charset=utf-8")
            return
        if u.path == "/api/state":
            qs = parse_qs(u.query)
            rid = (qs.get("run") or [None])[0]
            runs = list_runs()
            valid = {r["id"] for r in runs}
            if rid not in valid:
                rid = runs[0]["id"] if runs else None
            state = {"runs": runs, "run": load_run(rid) if rid else None}
            body = json.dumps(state, ensure_ascii=False).encode()
            self.send_body(body, "application/json; charset=utf-8")
            return
        self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard: http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
