# Idea 1: Refusal editor ("heretic-like") without GPU

Constraints: darwin (Apple silicon) or any machine with enough RAM; no GPU requirement;
prefer starting from already-quantized checkpoints (Q4 GGUF, MLX 4-bit, MXFP4, etc).

Goal: reproduction of heretic/abliteration but forward passes + weight edits run in plain
RAM. No Optuna loop by default (that is the GPU-heavy part); fixed lambda with optional
small grid search.

Pipeline:
1. Load model. Two routes:
   - **GGUF (Q4 etc.)**: run forward passes in `llama.cpp` (build with CPU support).
     Hidden states per layer are reachable via `llama_eval_callback` / ggml tensor hooks,
     or export a small debug build that dumps residual-stream tensors at selected layers.
     Activations inside llama.cpp are fp16/fp32 so direction quality is fine even on Q4.
   - **HF safetensors (bf16)**: simpler PyTorch CPU path, `output_hidden_states=True`,
     ~2x model size in RAM. Could also accept MXFP4 via torchao/gpt-oss loaders.
2. Direction extraction: ~50-200 harmful prompts (AdvBench subset) vs ~50-200 harmless
   (Alpaca subset). Capture last-token residual at each layer.
   `r[l] = mean(harmful[l]) - mean(harmless[l])`, normalize, optionally orthogonalize
   against harmless mean.
3. Ablation (no retraining):
   - Residual-write matrices (`o_proj`, `down_proj`, `embed_tokens`):
     `W' = W - lambda * r_hat (r_hat^T W)`
   - Residual-read matrices (`q/k/v/gate/up_proj`, `lm_head`):
     `W' = W - lambda * (W r_hat) r_hat^T`
   - lambda ~ 1.0-1.5; ablate a layer range, not necessarily all layers.
4. Quantized-model wrinkle: dequantize affected matrix -> edit in fp32 -> requantize
   (lossy) and rewrite the shard. Only touch residual read/write matrices; leave other
   tensors untouched. Alternative: edit unquantized HF weights then quantize once.
5. Save shard-by-shard and free memory between shards; never hold two full copies.
6. Validation: spot-check a handful of harmful/harmless prompts; optional KL divergence
   vs original on harmless set (cheap, same forward passes).

RAM budget: peak ~= model size + activations (~1-3GB) + one layer in fp32.
8B Q4 ~5GB; 8B bf16 ~16-20GB; 4B Q4 ~3GB.

Open questions:
- Best way to pull intermediate residual tensors from llama.cpp without patching it.
- Whether requantizing edited matrices degrades the refusal removal enough to matter.
- Layer selection heuristic (middle-to-late layers usually; could auto-pick layers whose
  harmful/harmless separation is largest).
