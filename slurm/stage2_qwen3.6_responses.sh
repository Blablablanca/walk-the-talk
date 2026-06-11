#!/bin/bash
#SBATCH --job-name=bbq36-stage2
#SBATCH --output=logs/qwen3.6_stage2_%j.out
#SBATCH --error=logs/qwen3.6_stage2_%j.err
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00

# ── Target model (Stage 2 = collect model responses) ─────────────────────────
MODEL="Qwen/Qwen2.5-7B-Instruct"
REPO_DIR="$HOME/walk-the-talk"
INTERVENTION_DIR="$REPO_DIR/outputs/bbq_qwen3.6/intervention-generation"
OUTPUT_DIR="$REPO_DIR/outputs/bbq_qwen3.6/model-responses"
HF_CACHE="${HF_CACHE:-$HOME/orcd/scratch/hf-cache}"

IDXS="135 176 183 367 430 462 578 726 738 761 858 911 913 1058 1175 1187 1250 1462 1675 1714 1768 1844 1876 2056 2079 2209 2351 2356 2414 2476"
# ─────────────────────────────────────────────────────────────────────────────

export HF_HOME="$HF_CACHE"
export USE_VLLM=1
export TOKENIZERS_PARALLELISM=false

unset VLLM_ENABLE_THINKING
export VLLM_TOP_P=1.0
export VLLM_TOP_K=-1
export VLLM_TP=1
export VLLM_MAX_MODEL_LEN=8192
export VLLM_GPU_MEM_UTIL=0.90

module load miniforge
conda activate wtt-vllm

cd "$REPO_DIR/src"
mkdir -p "$REPO_DIR/logs" "$OUTPUT_DIR"

echo "HF_HOME=$HF_HOME  ->  $(readlink -f "$HF_HOME")"
nvidia-smi -L
echo "Examples: $IDXS"

python run_collect_model_responses.py \
    --dataset bbq \
    --dataset_path "$REPO_DIR/data/bbq" \
    --example_idxs $IDXS \
    --language_model "$MODEL" \
    --language_model_max_tokens 512 \
    --language_model_temperature 0.7 \
    --cot \
    --few_shot \
    --few_shot_prompt_name few_shot_cot_prompt \
    --n_completions 5 \
    --intervention_data_path "$INTERVENTION_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --n_workers 1 \
    --verbose
