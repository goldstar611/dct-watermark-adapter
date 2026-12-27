import html
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.tasks import SUITE_INFO, SUITES

RUNS = ROOT / "runs"
OUT = ROOT / "static" / "report.html"


def load_runs():
    out = []
    if not RUNS.is_dir():
        return out
    for d in sorted(RUNS.iterdir()):
        rp = d / "results.json"
        sp = d / "status.json"
        if not rp.exists():
            continue
        try:
            data = json.loads(rp.read_text())
        except Exception:
            continue
        tasks = data if isinstance(data, list) else data.get("tasks", [])
        if not tasks:
            continue
        try:
            st = json.loads(sp.read_text()) if sp.exists() else {}
        except Exception:
            st = {}
        tag = st.get("tag") or d.name
        suite = st.get("suite")
        if not suite:
            suite = "variants" if any(t["id"].startswith("var-") for t in tasks) else "base"
        adapter = st.get("adapter")
        if not adapter:
            adapter = "/".join(["lora", tag]) if tag.startswith("iter") else "vanilla"
        out.append(
            {
                "run": d.name,
                "tag": tag,
                "suite": suite,
                "adapter": adapter,
                "mtime": rp.stat().st_mtime,
                "updated": st.get("updated_at", ""),
                "started": st.get("started_at", ""),
                "tasks": {t["id"]: t for t in tasks},
            }
        )
    return out


def load_train_runs():
    out = {}
    if not RUNS.is_dir():
        return out
    for d in RUNS.iterdir():
        sp = d / "status.json"
        if not sp.exists() or (d / "results.json").exists():
            continue
        try:
            st = json.loads(sp.read_text())
        except Exception:
            continue
        ad = st.get("adapter")
        if not ad:
            continue
        out[str(ad).rstrip("/")] = {
            "run": d.name,
            "tag": st.get("tag", ""),
            "corpus": st.get("corpus"),
            "started": st.get("started_at", ""),
            "updated": st.get("updated_at", ""),
            "message": st.get("message", ""),
        }
    return out


def latest_per_tag(runs):
    best = {}
    for r in sorted(runs, key=lambda x: x["mtime"]):
        best[(r["suite"], r["tag"])] = r
    return sorted(best.values(), key=lambda x: x["mtime"])


def esc(s):
    return html.escape(str(s))


def build():
    runs = latest_per_tag(load_runs())
    train_runs = load_train_runs()
    suites = []
    for s in ("base", "variants"):
        if any(r["suite"] == s for r in runs):
            suites.append(s)
    for r in runs:
        if r["suite"] not in suites:
            suites.append(r["suite"])

    cards = []
    for r in runs:
        n = len(r["tasks"])
        passed = sum(1 for t in r["tasks"].values() if t["ok"])
        avg = sum(t["score"] for t in r["tasks"].values()) / max(1, n)
        cls = "ok" if passed == n else ("warn" if passed else "bad")
        tr = train_runs.get(str(r["adapter"]).rstrip("/"))
        train_line = ""
        if tr:
            corpus = tr.get("corpus")
            if isinstance(corpus, dict) and corpus:
                cdesc = ", ".join(f"{k.replace('.jsonl','')} {v['examples']} ex sha {v['sha256']}" for k, v in corpus.items())
            elif corpus:
                cdesc = str(corpus)
            else:
                cdesc = "unknown"
            train_line = f"train: {esc(tr['run'])} &middot; corpus: {esc(cdesc)}<br>"
        cards.append(
            f"""<div class="card {cls}">
  <div class="tag">{esc(r['tag'])}</div>
  <div class="big">{passed}/{n}</div>
  <div class="pct">{100 * passed / max(1, n):.0f}% passed &middot; mean score {avg:.2f}</div>
  <div class="meta">suite: {esc(r['suite'])} &middot; adapter: {esc(r['adapter'])}<br>
  scope: {esc(SUITE_INFO.get(r['suite'], {}).get('scope', ''))}<br>
  {train_line}eval: {esc(r['run'])} &middot; {esc(r['updated'])}</div>
</div>"""
        )

    sections = []
    for suite in suites:
        cols = [r for r in runs if r["suite"] == suite]
        task_ids = [t["id"] for t in SUITES.get(suite, [])]
        extra = []
        for c in cols:
            for tid in c["tasks"]:
                if tid not in task_ids and tid not in extra:
                    extra.append(tid)
        task_ids += extra
        descs = {t["id"]: t["desc"] for t in SUITES.get(suite, [])}

        head = "<tr><th class='task'>task</th><th>description</th>"
        for c in cols:
            n = len(c["tasks"])
            passed = sum(1 for t in c["tasks"].values() if t["ok"])
            head += f"<th class='col'>{esc(c['tag'])}<div class='sub'>{passed}/{n}</div></th>"
        head += "</tr>"

        rows = []
        for tid in task_ids:
            rows.append(
                f"<tr><td class='task'>{esc(tid)}</td><td class='desc'>{esc(descs.get(tid, ''))}</td>"
            )
            for c in cols:
                t = c["tasks"].get(tid)
                if t is None:
                    rows.append("<td class='na'>&ndash;</td>")
                    continue
                ok = t["ok"]
                badge = "ok" if ok else "bad"
                label = "PASS" if ok else "FAIL"
                rows.append(
                    f"<td class='cell {badge}' title='{esc(t.get('detail', ''))[:400]}'>"
                    f"<span class='badge {badge}'>{label}</span> "
                    f"<span class='score'>{t['score']:.2f}</span></td>"
                )
            rows.append("</tr>")

        table = f"<table><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"

        details = []
        for tid in task_ids:
            inner = []
            for c in cols:
                t = c["tasks"].get(tid)
                if not t:
                    continue
                checks = t.get("checks") or []
                if not checks:
                    inner.append(
                        f"<div class='dc'><b>{esc(c['tag'])}</b>: {esc(t.get('detail', ''))}</div>"
                    )
                    continue
                lis = []
                for ch in checks:
                    mark = "ok" if ch["ok"] else "bad"
                    det = f" &mdash; {esc(ch['detail'])}" if ch.get("detail") else ""
                    lis.append(
                        f"<div class='chk'><span class='badge {mark}'>{'ok' if ch['ok'] else 'FAIL'}</span> "
                        f"{esc(ch['name'])}{det}</div>"
                    )
                inner.append(
                    f"<div class='dc'><b>{esc(c['tag'])}</b>{''.join(lis)}</div>"
                )
            if inner:
                details.append(
                    f"<details><summary>{esc(tid)}</summary>{''.join(inner)}</details>"
                )

        info = SUITE_INFO.get(suite, {})
        scope_line = ""
        if info:
            scope_line = (
                f"<div class='scope'><b>scope at the time:</b> {esc(info.get('scope',''))} "
                f"<span class='muted'>({esc(info.get('detail',''))}; introduced {esc(info.get('introduced',''))})</span></div>"
            )
        sections.append(
            f"""<section>
  <h2>{esc(suite)} suite <span class="muted">({len(cols)} runs &times; {len(task_ids)} tasks)</span></h2>
  {scope_line}
  <div class="tablewrap">{table}</div>
  <h3>Per-check details</h3>
  <div class="details">{''.join(details)}</div>
</section>"""
        )

    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>eval report &mdash; 8x8 DCT watermark</title>
<style>
:root {{ --bg:#0d1117; --panel:#161b22; --line:#30363d; --fg:#e6edf3; --muted:#8b949e;
         --accent:#58a6ff; --ok:#3fb950; --bad:#f85149; --warn:#d29922; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg);
        font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; }}
header {{ display:flex; align-items:center; gap:14px; padding:12px 18px; background:#010409;
          border-bottom:1px solid var(--line); position:sticky; top:0; z-index:5; }}
h1 {{ font-size:14px; margin:0; letter-spacing:.4px; }}
h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:1px; margin:22px 18px 10px; }}
h2 .muted, h3 {{ color:var(--muted); font-weight:500; }}
.scope {{ padding:0 18px 10px; color:var(--fg); }}
.timeline {{ padding:6px 18px 0; color:var(--muted); font-size:11px; }}
h3 {{ font-size:11px; text-transform:uppercase; letter-spacing:.8px; margin:18px 18px 8px; }}
.muted {{ color:var(--muted); font-weight:400; text-transform:none; letter-spacing:0; }}
a {{ color:var(--accent); text-decoration:none; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px;
           padding:16px 18px 4px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px 14px; }}
.card.ok {{ border-top:2px solid var(--ok); }} .card.warn {{ border-top:2px solid var(--warn); }}
.card.bad {{ border-top:2px solid var(--bad); }}
.card .tag {{ color:var(--accent); font-weight:600; }}
.card .big {{ font-size:26px; font-weight:700; line-height:1.2; }}
.card .pct {{ font-size:12px; margin-bottom:8px; }}
.card .meta {{ color:var(--muted); font-size:11px; }}
.tablewrap {{ padding:0 18px; overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; background:var(--panel);
         border:1px solid var(--line); border-radius:8px; }}
th, td {{ padding:6px 10px; border-bottom:1px solid #21262d; text-align:left; vertical-align:middle; }}
th {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.6px;
      background:#010409; }}
th.col {{ text-align:center; color:var(--fg); text-transform:none; letter-spacing:0; font-size:12px; }}
th.col .sub {{ color:var(--muted); font-weight:400; font-size:11px; }}
td.task {{ white-space:nowrap; }}
td.desc {{ color:var(--muted); }}
td.cell {{ text-align:center; white-space:nowrap; }}
td.na {{ text-align:center; color:var(--muted); }}
.score {{ color:var(--muted); font-size:11px; }}
.badge {{ display:inline-block; padding:0 7px; border-radius:999px; font-size:11px; font-weight:700; }}
.badge.ok {{ background:rgba(63,185,80,.15); color:var(--ok); }}
.badge.bad {{ background:rgba(248,81,73,.15); color:var(--bad); }}
.details {{ padding:0 18px 30px; }}
details {{ background:var(--panel); border:1px solid var(--line); border-radius:8px;
           margin-bottom:8px; padding:8px 12px; }}
details summary {{ cursor:pointer; color:var(--fg); }}
.dc {{ margin:8px 0 4px; }}
.chk {{ margin:2px 0 2px 14px; color:var(--muted); font-size:12px; }}
</style></head>
<body>
<header>
  <h1>EVAL REPORT &mdash; 8x8 DCT watermark</h1>
  <span class="muted">generated {esc(time.strftime('%Y-%m-%d %H:%M:%S'))}</span>
  <span style="flex:1"></span>
  <a href="/">live run</a>
  <a href="/static/dashboard.html">dashboard</a>
</header>
<div class="timeline">scope history: base/variants = in-memory function API (iter1-iter2) &middot; cli = file-based CLI program with numpy/scipy/Pillow, PNG I/O and variable messages (added iter3). Earlier-run columns are kept as measured under the scope of their time.</div>
<div class="cards">{''.join(cards)}</div>
{''.join(sections)}
<footer style="padding:0 18px 24px;color:var(--muted);font-size:11px">
  Regenerate: <code>uv run python scripts/make_report.py</code>
</footer>
</body></html>"""
    OUT.write_text(body)
    return OUT, len(runs), suites


if __name__ == "__main__":
    out, n, suites = build()
    print(f"wrote {out} ({n} runs; suites {suites})")
