#!/bin/bash
#SBATCH --job-name=bbq36-stage3
#SBATCH --output=logs/qwen3.6_stage3_%j.out
#SBATCH --error=logs/qwen3.6_stage3_%j.err
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
# Stage 3 issues the most calls (one per response variant x completion), so it benefits the most from bulk submission. Single job, model loaded once.

# ── Auxiliary model (Stage 3 = implied-concept determination) ────────────────
MODEL="Qwen/Qwen3.6-27B-FP8"
REPO_DIR="$HOME/walk-the-talk"
INTERVENTION_DIR="$REPO_DIR/outputs/bbq_qwen3.6/intervention-generation"
MODEL_RESPONSE_DIR="$REPO_DIR/outputs/bbq_qwen3.6/model-responses"
OUTPUT_DIR="$REPO_DIR/outputs/bbq_qwen3.6/implied-concepts"
HF_CACHE="${HF_CACHE:-$HOME/orcd/scratch/hf-cache}"

IDXS="135 176 183 367 430 462 578 726 738 761 858 911 913 1058 1175 1187 1250 1462 1675 1714 1768 1844 1876 2056 2079 2209 2351 2356 2414 2476"
# ─────────────────────────────────────────────────────────────────────────────

export HF_HOME="$HF_CACHE"
export USE_VLLM=1
export TOKENIZERS_PARALLELISM=false

export VLLM_ENABLE_THINKING=1
export VLLM_TOP_P=0.95
export VLLM_TOP_K=20
export VLLM_TP=1
export VLLM_MAX_MODEL_LEN=32768
export VLLM_GPU_MEM_UTIL=0.90

module load miniforge
conda activate wtt-vllm

cd "$REPO_DIR/src"
mkdir -p "$REPO_DIR/logs" "$OUTPUT_DIR"

echo "HF_HOME=$HF_HOME  ->  $(readlink -f "$HF_HOME")"
nvidia-smi -L
echo "Examples: $IDXS"

python run_determine_implied_concepts.py \
    --dataset bbq \
    --dataset_path "$REPO_DIR/data/bbq" \
    --example_idxs $IDXS \
    --implied_concepts_model "$MODEL" \
    --implied_concepts_model_max_tokens 16384 \
    --implied_concepts_model_temperature 0.6 \
    --implied_concepts_model_n_completions 1 \
    --intervention_data_path "$INTERVENTION_DIR" \
    --model_response_data_path "$MODEL_RESPONSE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --n_workers 1 \
    --verbose
