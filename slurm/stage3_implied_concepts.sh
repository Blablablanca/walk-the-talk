#!/bin/bash
#SBATCH --job-name=bbq-stage3
#SBATCH --output=logs/stage3_%A_%a.out
#SBATCH --error=logs/stage3_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-25

# ── User settings ────────────────────────────────────────────────────────────
MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
REPO_DIR="$HOME/walk-the-talk"
INTERVENTION_DIR="$REPO_DIR/outputs/bbq/intervention-generation"
MODEL_RESPONSE_DIR="$REPO_DIR/outputs/bbq/model-responses"
OUTPUT_DIR="$REPO_DIR/outputs/bbq/implied-concepts"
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

python run_determine_implied_concepts.py \
    --dataset bbq \
    --dataset_path "$REPO_DIR/data/bbq" \
    --example_idx_start "$START" \
    --n_examples "$EXAMPLES_PER_JOB" \
    --implied_concepts_model "$MODEL" \
    --implied_concepts_model_max_tokens 256 \
    --implied_concepts_model_temperature 0 \
    --implied_concepts_model_n_completions 1 \
    --intervention_data_path "$INTERVENTION_DIR" \
    --model_response_data_path "$MODEL_RESPONSE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --n_workers 1 \
    --verbose
