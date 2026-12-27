import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.harness import grade_cli_task, grade_task
from eval.tasks import SUITES, build_prompt
from scripts.runlog import RunLog


def extract_code(text, cli=False):
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*[ \t]*\n(.*?)```", text, re.S)
    blocks = [re.sub(r"^```[a-zA-Z0-9_+-]*[ \t]*\n", "", b) for b in blocks]
    if cli:
        cand = [b for b in blocks if "argparse" in b or "__main__" in b]
        if not cand:
            cand = blocks
        if cand:
            return max(cand, key=len).strip() + "\n"
        if "__main__" in text or "argparse" in text:
            return text.strip() + "\n"
        return None
    blocks = [b for b in blocks if "def embed(" in b]
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    m = re.search(r"```[a-zA-Z0-9_+-]*[ \t]*\n(.*)", text, re.S)
    if m and "def embed(" in m.group(1):
        code = re.sub(r"^```[a-zA-Z0-9_+-]*[ \t]*\n", "", m.group(1))
        return re.sub(r"\n?```\s*$", "", code).strip() + "\n"
    if "def embed(" in text:
        return text.strip() + "\n"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--suite", choices=sorted(SUITES), default="base")
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--candidate", default="", help="grade a fixed .py file (no model call)")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--adapter-path", default="", help="LoRA adapter dir to load on top of --model")
    args = ap.parse_args()

    tasks = list(SUITES[args.suite])
    if args.only:
        want = [s.strip() for s in args.only.split(",") if s.strip()]
        tasks = [t for t in tasks if t["id"] in want]
    if args.limit:
        tasks = tasks[: args.limit]

    log = RunLog(stage="loading")
    log.set_status(
        total=len(tasks), started_at=log.now(), tag=args.tag, model=args.model,
        suite=args.suite, adapter=args.adapter_path or "vanilla",
        message=f"Loading model for {args.tag} eval ({len(tasks)} {args.suite} tasks) ...",
    )
    log.note(
        f"Starting `{args.tag}` run: {len(tasks)} 8x8-DCT watermark tasks, "
        f"max_tokens={args.max_tokens}, temp={args.temp}. Grading is isolated-subprocess "
        f"(embed and extract never share state), with hidden payloads/keys/images."
    )
    tasks_dir = log.dir / "tasks"
    tasks_dir.mkdir(exist_ok=True)

    model = tokenizer = None
    if not args.candidate:
        t0 = time.time()
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        sampler = make_sampler(temp=args.temp)
        logits_processors = make_logits_processors(
            repetition_penalty=args.repetition_penalty,
            repetition_context_size=64,
        )

        model, tokenizer = load(args.model, adapter_path=args.adapter_path or None)
        log.note(f"Model loaded in {time.time() - t0:.1f}s. Generating candidate code task by task.")
    else:
        fixed = Path(args.candidate).read_text()

    results = []
    for i, task in enumerate(tasks, 1):
        prompt = build_prompt(task)
        log.set_status(
            stage="generate",
            message=f"[{i}/{len(tasks)}] {task['id']}: {task['desc']}",
            total=len(tasks),
            passed=sum(1 for r in results if r["ok"]),
            failed=sum(1 for r in results if not r["ok"]),
        )
        t_gen = time.time()
        if args.candidate:
            text = fixed
        else:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=True,
            )
            try:
                pieces = []
                for resp in stream_generate(
                    model, tokenizer, prompt=ids,
                    max_tokens=args.max_tokens, sampler=sampler,
                    logits_processors=logits_processors,
                ):
                    pieces.append(resp.text)
                    acc = "".join(pieces)
                    marker = "argparse" in acc or "__main__" in acc or "def embed" in acc
                    if acc.count("```") >= 2 and marker:
                        break
                text = "".join(pieces)
            except Exception as e:
                text = f"```python\n# generation error: {e!r}\n```"
        gen_ms = (time.time() - t_gen) * 1000
        (tasks_dir / f"{task['id']}.raw.txt").write_text(text)
        cli = task.get("kind") == "cli"
        code = extract_code(text, cli=cli)
        workdir = log.dir / "work" / task["id"]
        if code is None:
            res = {
                "id": task["id"], "ok": False, "score": 0.0,
                "checks_passed": 0, "checks_total": 0,
                "checks": [], "detail": "no python code block in output",
            }
            (tasks_dir / f"{task['id']}.txt").write_text(text)
        else:
            (tasks_dir / f"{task['id']}.py").write_text(code)
            try:
                res = grade_cli_task(task, code, workdir) if cli else grade_task(task, code, workdir)
            except Exception as e:
                res = {
                    "id": task["id"], "ok": False, "score": 0.0,
                    "checks_passed": 0, "checks_total": 0,
                    "checks": [], "detail": f"grading error: {e!r}",
                }
        res["gen_ms"] = round(gen_ms)
        results.append(res)
        summary = (
            f"score={res['score']:.2f} checks={res['checks_passed']}/{res['checks_total']} | "
            + res["detail"][:1500]
        )
        log.event(
            stage="dct-eval",
            item_id=task["id"],
            ok=res["ok"],
            score=res["score"],
            ms=gen_ms,
            output=summary,
        )
        log.set_status(
            stage="grading",
            passed=sum(1 for r in results if r["ok"]),
            failed=sum(1 for r in results if not r["ok"]),
        )

    passed = sum(1 for r in results if r["ok"])
    rate = passed / len(results) if results else 0.0
    (log.dir / "results.json").write_text(json.dumps(results, indent=2))
    log.set_status(
        stage="done",
        total=len(tasks),
        passed=passed,
        failed=len(results) - passed,
        message=f"{passed}/{len(results)} tasks passed (pass rate {rate:.0%})",
    )
    failed_ids = [r["id"] for r in results if not r["ok"]]
    log.note(
        f"`{args.tag}` finished: {passed}/{len(results)} passed ({rate:.0%}). "
        + (f"Failed: {', '.join(failed_ids)}." if failed_ids else "All tasks passed.")
    )


if __name__ == "__main__":
    main()
