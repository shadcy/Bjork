#!/bin/bash
#SBATCH --job-name=node_full_run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=48:00:00
#SBATCH --output=logs/node_full_run_%j.out
#SBATCH --error=logs/node_full_run_%j.err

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

mkdir -p logs results/node_full_run/checkpoints results/node_full_run/eval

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
echo " Starting Complete & Clean Neural ODE Run on PARAM Rudra"
echo " Job ID: $SLURM_JOB_ID | Host: $(hostname)"
echo " Start Time: $(date)"
echo " Python: $PYTHON_BIN"
echo "=========================================================="

if [[ "$PYTHON_BIN" != *"bjork"* ]]; then
    echo "ERROR: Active python is not the 'bjork' conda environment: $PYTHON_BIN" >&2
    exit 1
fi

nvidia-smi
"$PYTHON_BIN" -c "
import torch, sys
if not torch.cuda.is_available():
    print('ERROR: CUDA is not available!', file=sys.stderr)
    sys.exit(1)
print(f'CUDA Verified: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})')
"

# Resolve train & validation directories
if [ -n "$1" ]; then
    DATA_BASE="$1"
elif [ -d "/scratch/$USER/fastmri_knee" ]; then
    DATA_BASE="/scratch/$USER/fastmri_knee"
else
    DATA_BASE="./data/fastmri_knee"
fi

TRAIN_DIR="$DATA_BASE/multicoil_train"
VAL_DIR="$DATA_BASE/multicoil_val"
if [ ! -d "$VAL_DIR" ]; then
    echo "Warning: $VAL_DIR not found; falling back to $TRAIN_DIR for validation."
    VAL_DIR="$TRAIN_DIR"
fi

EPOCHS="${EPOCHS:-30}"
ODE_METHOD="${ODE_METHOD:-rk4}"
ODE_STEPS="${ODE_STEPS:-4}"
TRAJ_MODE="${TRAJ_MODE:-bspline}"

echo "Train Dir : $TRAIN_DIR"
echo "Val Dir   : $VAL_DIR"
echo "Epochs    : $EPOCHS | ODE: $ODE_METHOD ($ODE_STEPS steps) | Traj: $TRAJ_MODE"

# 1. Pre-flight verification
"$PYTHON_BIN" scripts/check_environment.py results/node_full_run/environment.txt
"$PYTHON_BIN" verify_setup.py

# 2. Full clean Neural ODE training
SAVE_DIR="results/node_full_run/checkpoints"
"$PYTHON_BIN" train.py \
    --model node \
    --ode_method "$ODE_METHOD" \
    --ode_steps "$ODE_STEPS" \
    --traj_mode "$TRAJ_MODE" \
    --data_path "$TRAIN_DIR" \
    --val_path "$VAL_DIR" \
    --save_dir "$SAVE_DIR" \
    --epochs "$EPOCHS" \
    --batch_size 1 \
    --im_size 320 \
    --ncoils 15 \
    --num_shots 16 \
    --nfe 512 \
    --decim 4 \
    --filters 64 \
    --layers 5 \
    --modl_tol 1e-4 \
    --lr_recon 1e-4 \
    --lr_traj 5e-4 \
    --g_max 4.0 \
    --s_max 15000.0 \
    --lambda_g 1e-3 \
    --lambda_s 1e-4 \
    --num_workers 4 \
    --device cuda:0 \
    --log_interval 50

# 3. Evaluate best checkpoint on validation split
"$PYTHON_BIN" test.py \
    --checkpoint "$SAVE_DIR/checkpoint_best.pth" \
    --data_path "$VAL_DIR" \
    --out_dir "results/node_full_run/eval" \
    --save_images \
    --max_save_images 20 \
    --device cuda:0

echo "=========================================================="
echo " Complete & Clean Neural ODE Run Finished at: $(date)"
echo "=========================================================="
