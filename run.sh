#!/usr/bin/env bash
set -euo pipefail

# ARGOT/RIGOT current running version:
# OT-guided relational graph construction + trajectory evidence verification.
#
# Example:
#   bash run.sh
#   DATA=MMLU_Pro EVAL=test NUM_PROC=4 bash run.sh
#   DATA=human_eval EVAL=test bash run.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA="${DATA:-GPQA}"
EVAL="${EVAL:-test}"
REFERENCE_MODELS="${REFERENCE_MODELS:-qwen,qwen_coder,mathstral,biomedical_llama,finance_llama,saul}"
META_LLM="${META_LLM:-qwen}"

GRAPH_BUILD_METHOD="${GRAPH_BUILD_METHOD:-ot_causal}"
GRAPH_POOLING_METHOD="${GRAPH_POOLING_METHOD:-trace_synth}"
MAX_IN_EDGES="${MAX_IN_EDGES:-2}"
TOP_K="${TOP_K:-3}"
THRESHOLD="${THRESHOLD:-0.05}"
ROUNDS="${ROUNDS:-1}"

TEMPERATURE="${TEMPERATURE:-0.7}"
MAX_TOKENS="${MAX_TOKENS:-800}"
NUM_PROC="${NUM_PROC:-1}"
SEED="${SEED:-0}"

export GOA_OUTPUT_ROOT="${GOA_OUTPUT_ROOT:-outputs}"

cmd=(
    python main.py
    --data "$DATA"
    --eval "$EVAL"
    --reference_models "$REFERENCE_MODELS"
    --meta_llm "$META_LLM"
    --graph_build_method "$GRAPH_BUILD_METHOD"
    --graph_pooling_method "$GRAPH_POOLING_METHOD"
    --max_in_edges "$MAX_IN_EDGES"
    --top_k "$TOP_K"
    --threshold "$THRESHOLD"
    --rounds "$ROUNDS"
    --temperature "$TEMPERATURE"
    --max_tokens "$MAX_TOKENS"
    --num_proc "$NUM_PROC"
    --seed "$SEED"
)

if [[ -n "${OUTPUT_FILE_NAME:-}" ]]; then
    cmd+=(--output_file_name "$OUTPUT_FILE_NAME")
fi

echo "Running ARGOT/RIGOT with:"
printf '  %q' "${cmd[@]}"
echo

"${cmd[@]}"
