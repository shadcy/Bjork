#!/bin/bash
#SBATCH --job-name=bjork_vs_node_cmp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=logs/compare_bjork_vs_node_%j.out
#SBATCH --error=logs/compare_bjork_vs_node_%j.err

set -e
export PYTHONUNBUFFERED=1

if [ -n "$SLURM_SUBMIT_DIR" ]; then
    cd "$SLURM_SUBMIT_DIR"
elif [ -d "$HOME/projects/Bjork" ]; then
    cd "$HOME/projects/Bjork"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    cd "$SCRIPT_DIR"
fi

mkdir -p logs results/comparison_bjork_vs_node

if command -v module &> /dev/null; then
    module load cuda/12.1 2>/dev/null || module load cuda/12.4 2>/dev/null || module load cuda/11.8 2>/dev/null || true
fi

# Activate bjork conda environment (never run in base)
if command -v conda &> /dev/null; then
    eval "$(conda shell.bash hook 2>/dev/null || true)"
    conda activate bjork 2>/dev/null || conda activate "$HOME/.conda/envs/bjork" 2>/dev/null || true
fi
if [ -d "$HOME/.conda/envs/bjork/bin" ]; then
    export PATH="$HOME/.conda/envs/bjork/bin:$PATH"
fi

PYTHON_BIN="$(which python)"
echo "=========================================================="
echo " BJORK vs Neural ODE Head-to-Head Comparison on PARAM Rudra"
echo " Job ID: $SLURM_JOB_ID | Host: $(hostname)"
echo " Start Time: $(date)"
echo " Python: $PYTHON_BIN"
echo "=========================================================="

if [[ "$PYTHON_BIN" != *"bjork"* ]]; then
    echo "ERROR: Active python is not the 'bjork' conda environment: $PYTHON_BIN" >&2
    exit 1
fi

if [ -n "$1" ]; then
    DATA_BASE="$1"
elif [ -d "/scratch/$USER/fastmri_knee" ]; then
    DATA_BASE="/scratch/$USER/fastmri_knee"
else
    DATA_BASE="./data/fastmri_knee"
fi

VAL_DIR="$DATA_BASE/multicoil_val"
if [ ! -d "$VAL_DIR" ]; then
    VAL_DIR="$DATA_BASE/multicoil_train"
fi

BJORK_CKPT="${BJORK_CKPT:-results/bjork_full_run/checkpoints/checkpoint_best.pth}"
NODE_CKPT="${NODE_CKPT:-results/node_full_run/checkpoints/checkpoint_best.pth}"

"$PYTHON_BIN" compare_bjork_vs_node.py \
    --bjork_ckpt "$BJORK_CKPT" \
    --node_ckpt "$NODE_CKPT" \
    --data_path "$VAL_DIR" \
    --out_dir "results/comparison_bjork_vs_node" \
    --device cuda:0

echo "=========================================================="
echo " Comparison Finished at: $(date)"
echo "=========================================================="
