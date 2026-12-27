import json
import pathlib
import time

RUNS = pathlib.Path("runs")


class RunLog:
    def __init__(self, run_id=None, stage="init"):
        if run_id is None:
            run_id = time.strftime("%Y%m%d-%H%M%S")
        self.id = run_id
        self.dir = RUNS / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.dir / "progress.jsonl"
        self.status_path = self.dir / "status.json"
        self.notes_path = self.dir / "notes.md"
        self.set_status(stage=stage, run_id=run_id)

    @staticmethod
    def now():
        return time.strftime("%Y-%m-%dT%H:%M:%S")

    def set_status(self, **kw):
        cur = {}
        if self.status_path.exists():
            try:
                cur = json.loads(self.status_path.read_text())
            except Exception:
                cur = {}
        cur.update(kw)
        cur["updated_at"] = self.now()
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=2))
        tmp.replace(self.status_path)

    def event(self, **kw):
        kw.setdefault("ts", self.now())
        with self.events_path.open("a") as f:
            f.write(json.dumps(kw, ensure_ascii=False) + "\n")
            f.flush()

    def note(self, text):
        first = not self.notes_path.exists()
        with self.notes_path.open("a") as f:
            if first:
                f.write(f"# Notes - run {self.id}\n")
            f.write(f"\n**{time.strftime('%H:%M:%S')}** - {text.strip()}\n")
            f.flush()

    def clear_notes(self):
        if self.notes_path.exists():
            self.notes_path.unlink()
