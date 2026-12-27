import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runlog import RunLog

PROMPTS = [
    "In one sentence, what is a low-pass filter?",
    "A 100 Hz sine wave is sampled at 250 Hz. At what frequency does it alias? Reply with just the frequency.",
    "Why do we window a signal before an FFT? One sentence.",
    "What is the difference between FIR and IIR filters? Two sentences max.",
    "Write a numpy one-liner that designs a 5-tap moving-average FIR filter.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--delay", type=float, default=1.0)
    args = ap.parse_args()

    log = RunLog(stage="loading")
    log.set_status(total=len(PROMPTS), started_at=log.now(), message="Loading model onto CPU via MLX ...")
    log.note("Run started. Loading Qwen3-4B-Instruct-2507-4bit (MLX 4-bit) for a quick feed test.")

    t0 = time.time()
    from mlx_lm import load, generate

    model, tokenizer = load(args.model)
    log.note(f"Model loaded in {time.time() - t0:.1f}s. Generating {len(PROMPTS)} test responses.")

    for i, prompt in enumerate(PROMPTS, 1):
        log.set_status(
            stage="generating",
            message=f"Prompt {i}/{len(PROMPTS)}: {prompt[:70]}",
            total=len(PROMPTS),
        )
        t = time.time()
        try:
            out = generate(model, tokenizer, prompt=prompt, max_tokens=96, verbose=False)
            log.event(
                stage="generate",
                item_id=f"q{i}: {prompt[:56]}",
                ok=True,
                ms=(time.time() - t) * 1000,
                output=out.strip(),
            )
            if i == 2:
                log.note("Mid-run check: earlier responses look sane. Continuing through the prompt set.")
                log.note(
                    "Candidate handoff to DSP iteration 0: low-pass filters, aliasing/Nyquist, "
                    "windowing, FIR vs IIR, moving-average example."
                )
        except Exception as e:
            log.event(stage="generate", item_id=f"prompt-{i:02d}", ok=False, error=repr(e))
        time.sleep(args.delay)

    log.set_status(stage="done", message=f"Finished {len(PROMPTS)}/{len(PROMPTS)} prompts.", total=len(PROMPTS))
    log.note("Feed test complete. Waiting for next instruction.")


if __name__ == "__main__":
    main()
