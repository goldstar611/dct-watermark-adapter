# Idea 2: "Blank adapter" learner (QLoRA on already-quantized model) + OpenAI-compatible server

Scope decision:
- Dev / local environment (M4, 16GB): base = Qwen3-4B-Instruct-2507, MLX 4-bit
  (`mlx-community/Qwen3-4B-Instruct-2507-4bit`), train with `mlx_lm.lora`, serve with
  `mlx_lm.server`. Data curation + eval pipeline built here first.
- Later, scaled-up research project: base = Qwen4-35B-A3B on a non-MLX environment
  (llama.cpp / vLLM-class stack). Same corpus and adapter contract, different runtime.
  Deferred; do not couple the data pipeline to MLX specifics.

Constraints: darwin (Apple silicon) or any machine with enough RAM; no GPU requirement;
prefer starting from already-quantized checkpoints (Q4 GGUF, MLX 4-bit, MXFP4, etc).

Goal: load a vanilla quantized model with a fresh (blank) LoRA adapter, train it on local
corpus (research papers, project notes, failure post-mortems, do/don't rules), freeze and
save the adapter, then serve base+adapter through an OpenAI `/v1/chat/completions` API.

Key constraint: the adapter is tied to the exact base checkpoint + tokenizer + quantization
format. A LoRA trained on one quant format does not transfer to another.

Routes (pick one, keep the same runtime for train and serve):
1. **MLX (darwin, unified memory)** - best fit for this machine.
   - Base: pre-quantized MLX 4-bit model (e.g. `mlx-community/*-4bit`).
   - Train: `mlx_lm.lora --model <4bit-model> --train --adapter-path <dir> --data <dir>`
     (frozen quantized weights, low-rank adapters in fp16; unified memory only).
   - Data format: mlx expects `train.jsonl` / `valid.jsonl` chat records.
   - Freeze/save: adapter dir is standalone; optionally fuse (`mlx_lm.fuse`) into a new
     4-bit model for a single-artifact checkpoint.
   - Serve: `mlx_lm.server --model <model> --adapter-path <dir>` (OpenAI-compatible).
     Local prompt-cache patch adds `--prompt-cache-two-tier` (alias
     `--prompt-cache-system-only`); see `README.md` for KV-quantization and memory flags.
2. **llama.cpp (GGUF Q4/MXFP4, any CPU)**
   - Train: `llama-finetune` / `llama.cpp` LoRA training over a quantized GGUF; CPU-only,
     slow, limited context and LoRA setup; produces a GGUF LoRA adapter.
   - Serve: `llama-server --model model.gguf --lora adapter.gguf` (OpenAI-compatible).
   - Restriction: adapter must match the quantization used for training.
3. **Transformers + bitsandbytes NF4 (source HF weights, not pre-quantized)**: only if
   starting from original bf16 weights; on CPU it is slow/awkward, so fallback only.

Training notes:
- "Blank adapter" = LoRA initialized to zeros (B=0) so at step 0 model output == vanilla
  model. Rank 8-16 typical for style/fact adaptation; increase for new knowledge.
- Curate data: dedupe, chunk long papers, mix in a small generic replay set to limit
  forgetting, keep a held-out set to measure both target-task gain and regression.
- Store metadata with the adapter: base repo + revision, quant config, tokenizer hash,
  training command, data hash.
- Locking: base weights are never trained; freezing = stop training + `fuse` or keep
  adapter immutable. Multiple adapters over one base can be swapped at serve time.
- Optional: registry dir of named adapters (project A, project B) served on one port.

## Task domain: invisible image watermarking (8x8 DCT only)

Chosen task for the live corrections loop: the model writes a Python module implementing
invisible watermarking with an **8x8 block DCT** scheme. DWT is explicitly out of scope
(DCT is easier for a small model: no filter bank/boundary logic, inverse is the same code,
and the block grid is JPEG-compatible).

Why this task: deterministic, objective grading (PSNR + bit error rate), no subjective
"looks right", directly measurable progress, and it exercises the kind of DSP coding the
adapter is meant to learn.

Contract (frozen; hidden grader imports it, not the model's own tests):
- Module `watermark.py` exposing exactly:
  `embed(img: np.ndarray, payload: bytes, key: int) -> np.ndarray`
  `extract(img: np.ndarray, key: int) -> bytes`
- `img`: uint8 (H, W, 3) RGB, H and W multiples of 8, >= 64; `embed` returns same
  shape/dtype, must not modify input; extract returns exactly `payload` length bytes.
- Keyed (extract only gets image + key). Embed and extract are run in **separate
  subprocesses** so no in-memory state or side files can carry the payload.
- Hidden data: payload bytes, keys, synthetic images, attack seeds. Prompts disclose only
  payload length, PSNR minimum, and attack type/strength/threshold.
- Invisibility: PSNR(original, watermarked) >= task minimum.
- Robustness: bit error rate after attack <= task threshold; exact on clean.
- Synthetic test images are generated deterministically by the grader (gradient/sinusoid
  and checkerboard texture, 96-160 px, RGB). `/tmp/lenna.png` is the photo case (the
  file is 250x250, so the harness center-crops it to 248x248 to get multiples of 8).
- "8x8 DCT required" is a task instruction, not enforced structurally; the attack tiers
  (JPEG, noise) are what reject non-DCT tricks like pixel LSB in practice.

Iteration-0 tasks (`eval/tasks.py`): 8 tasks spanning a difficulty ladder:
- dct-clean-basic (16B, PSNR>=38, clean)
- dct-clean-quality (16B, PSNR>=42)
- dct-jpeg-80 (16B, JPEG q80, BER<=2%)
- dct-jpeg-60 (16B, JPEG q60, BER<=5%)
- dct-noise-2 (16B, Gaussian sigma=2, BER<=2%)
- dct-capacity-32 (32B, clean)
- dct-synthetic (16B, 3 unseen synthetic images)
- dct-keyed (two independent payloads/keys on the same image)

Grading/tooling:
- `eval/tasks.py` task configs + prompt builder; `eval/harness.py` isolation runner,
  attacks, PSNR/BER, per-check scoring; `eval/worker.py` subprocess worker.
- `scripts/run_eval.py` loads the base model, generates candidate code from each prompt,
  grades it, logs live to the dashboard, saves candidates to `runs/<id>/tasks/<id>.py` and
  results to `runs/<id>/results.json`.
- Success metric: pass rate on the 8 held-out tasks, vanilla baseline vs LoRA, plus
  per-task PSNR and BER numbers. Not "looks right".

Corpus plan (grown from real failures, in the live loop):
- Each failure mode seen on the dashboard becomes a targeted example: PSNR too low
  (coeff perturb spreads over block -> use mid-band coeff, small delta, repetition),
  BER ~0.5 (bit/block mapping mismatch or sync drift), JPEG failure (quantization step at
  q60 exceeds QIM delta), noise failure (no repetition/spreading).
- Mix ~70% short skill tasks (implement QIM embed, implement correlation/QIM extract,
  write attack harness, fix a given failing module) with ~30% end-to-end DCT episodes.
- Hold out eval task variants; never include eval prompts/payloads/keys/images in training.
- Include only clean training episodes in loss-friendly format (assistant turns only).

Open questions:
- Whether raw papers should be distilled into Q/A pairs instead of trained as raw text
  (probably yes; raw docs waste context and dilute signal).
- Whether to keep adapter separate (hot-swap) or fuse into a single GGUF/MLX model.
- Serving one base with multiple swappable adapters vs one process per adapter.
- When to add harder 8x8 DCT rungs (crop/scale, brightness/contrast, 64B capacity) and
  when the adapter beats the prompt baseline.
