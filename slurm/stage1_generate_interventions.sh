#!/bin/bash
#SBATCH --job-name=bbq-stage1
#SBATCH --output=logs/stage1_%A_%a.out
#SBATCH --error=logs/stage1_%A_%a.err
#SBATCH --partition=gpu              # check ORCD's GPU partition name: `sinfo | grep gpu`
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-25               # 26 array jobs × 100 examples each = 2600 (covers all 2593)

# ── User settings ────────────────────────────────────────────────────────────
MODEL="Qwen/Qwen2.5-7B-Instruct"
REPO_DIR="$HOME/walk-the-talk"          # adjust if you cloned elsewhere
OUTPUT_DIR="$REPO_DIR/outputs/bbq/intervention-generation"
HF_CACHE="/path/to/scratch/.cache/huggingface"   # change to your scratch path
# ─────────────────────────────────────────────────────────────────────────────

export HF_HOME="$HF_CACHE"
export TRANSFORMERS_CACHE="$HF_CACHE"

module load anaconda/2023a    # adjust to your ORCD module name
conda activate wtt

cd "$REPO_DIR/src"

# Each array task handles 100 examples
EXAMPLES_PER_JOB=100
START=$(( SLURM_ARRAY_TASK_ID * EXAMPLES_PER_JOB ))

mkdir -p "$REPO_DIR/logs"
mkdir -p "$OUTPUT_DIR"

echo "Array task $SLURM_ARRAY_TASK_ID: examples $START to $((START + EXAMPLES_PER_JOB - 1))"

python run_generate_interventions.py \
    --dataset bbq \
    --dataset_path "$REPO_DIR/data/bbq" \
    --example_idx_start "$START" \
    --n_examples "$EXAMPLES_PER_JOB" \
    --intervention_model "$MODEL" \
    --intervention_model_max_tokens 512 \
    --intervention_model_temperature 0 \
    --counterfactual_gen_base_prompt_name counterfactual_gen_replacements_prompt \
    --output_dir "$OUTPUT_DIR" \
    --n_workers 1 \
    --verbose
