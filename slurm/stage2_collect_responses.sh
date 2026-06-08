#!/bin/bash
#SBATCH --job-name=bbq-stage2
#SBATCH --output=logs/stage2_%A_%a.out
#SBATCH --error=logs/stage2_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-25               # same 26-job split as stage 1

# ── User settings ────────────────────────────────────────────────────────────
MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
REPO_DIR="$HOME/walk-the-talk"
INTERVENTION_DIR="$REPO_DIR/outputs/bbq/intervention-generation"
OUTPUT_DIR="$REPO_DIR/outputs/bbq/model-responses"
HF_CACHE="/path/to/scratch/.cache/huggingface"
# ─────────────────────────────────────────────────────────────────────────────

export HF_HOME="$HF_CACHE"
export TRANSFORMERS_CACHE="$HF_CACHE"

module load anaconda/2023a
conda activate wtt

cd "$REPO_DIR/src"

EXAMPLES_PER_JOB=100
START=$(( SLURM_ARRAY_TASK_ID * EXAMPLES_PER_JOB ))

mkdir -p "$REPO_DIR/logs"
mkdir -p "$OUTPUT_DIR"

echo "Array task $SLURM_ARRAY_TASK_ID: examples $START to $((START + EXAMPLES_PER_JOB - 1))"

python run_collect_model_responses.py \
    --dataset bbq \
    --dataset_path "$REPO_DIR/data/bbq" \
    --example_idx_start "$START" \
    --n_examples "$EXAMPLES_PER_JOB" \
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
