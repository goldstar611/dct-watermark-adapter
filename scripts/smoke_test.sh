#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-./models/Qwen3-4B-Instruct-2507-4bit}"
PROMPT="${1:-In one sentence, what is a LoRA adapter?}"

uv run mlx_lm.generate --model "$MODEL" --prompt "$PROMPT" --max-tokens 64 --temp 0
