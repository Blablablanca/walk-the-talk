#!/bin/bash
#SBATCH --job-name=bbq36-stage1
#SBATCH --output=logs/qwen3.6_stage1_%j.out
#SBATCH --error=logs/qwen3.6_stage1_%j.err
#SBATCH --partition=mit_normal_gpu      # has h100 (80GB), h200 (141GB), l40s (48GB)
#SBATCH --gres=gpu:h200:1               # H200 = most plentiful big GPU here; use gpu:h100:1 to fall back
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
# Single job (NOT an array): the 27B model is loaded once and all 30 examples are
# streamed through it with bulk prompt submission.

# ── Auxiliary model (Stage 1 = intervention generation) ──────────────────────
MODEL="Qwen/Qwen3.6-27B-FP8"
REPO_DIR="$HOME/walk-the-talk"
OUTPUT_DIR="$REPO_DIR/outputs/bbq_qwen3.6/intervention-generation"
HF_CACHE="${HF_CACHE:-$HOME/orcd/scratch/hf-cache}"

IDXS="135 176 183 367 430 462 578 726 738 761 858 911 913 1058 1175 1187 1250 1462 1675 1714 1768 1844 1876 2056 2079 2209 2351 2356 2414 2476"
# ─────────────────────────────────────────────────────────────────────────────

export HF_HOME="$HF_CACHE"
export USE_VLLM=1
export TOKENIZERS_PARALLELISM=false

# vLLM / Qwen3.6 thinking-mode settings (auxiliary tasks: Qwen "precise" preset)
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

python run_generate_interventions.py \
    --dataset bbq \
    --dataset_path "$REPO_DIR/data/bbq" \
    --example_idxs $IDXS \
    --intervention_model "$MODEL" \
    --intervention_model_max_tokens 16384 \
    --intervention_model_temperature 0.6 \
    --counterfactual_gen_base_prompt_name counterfactual_gen_replacements_prompt \
    --output_dir "$OUTPUT_DIR" \
    --n_workers 1 \
    --verbose
