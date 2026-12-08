#!/bin/bash
#SBATCH --job-name=fastmri_install
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=small
#SBATCH --time=24:00:00
#SBATCH --output=logs/install_dataset_%j.out
#SBATCH --error=logs/install_dataset_%j.err

set -e

if [ -n "$SLURM_SUBMIT_DIR" ]; then
    cd "$SLURM_SUBMIT_DIR"
elif [ -d "$HOME/projects/Bjork" ]; then
    cd "$HOME/projects/Bjork"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    cd "$SCRIPT_DIR"
fi

mkdir -p logs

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
echo " FastMRI Complete Dataset Installation (SLURM)"
echo " Job ID: $SLURM_JOB_ID | Host: $(hostname)"
echo " Start Time: $(date)"
echo " Python: $PYTHON_BIN"
echo "=========================================================="

if [[ "$PYTHON_BIN" != *"bjork"* ]]; then
    echo "ERROR: Active python is not the 'bjork' conda environment: $PYTHON_BIN" >&2
    exit 1
fi

"$PYTHON_BIN" scripts/auto_install_knee.py --all --skip-pip "$@"

echo "=========================================================="
echo " Dataset Installation Finished at: $(date)"
echo "=========================================================="
