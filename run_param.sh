#!/bin/bash
# run_param.sh - Helper script to run or submit BJORK on PARAM cluster

set -e

echo "=== PARAM Cluster BJORK Runner ==="
echo "Usage: "
echo "  bash run_param.sh install               -> Auto-download, selective extract, prepare manifests"
echo "  bash run_param.sh install-all           -> Download & extract complete multicoil knee dataset"
echo "  bash run_param.sh schedule-all          -> Schedule dataset install + parallel BJORK & Neural ODE + comparison"
echo "  bash run_param.sh schedule-full [dir]   -> Schedule parallel full BJORK & Neural ODE runs + comparison"
echo "  bash run_param.sh compare-full [dir]    -> Run comparison evaluation on trained BJORK & Neural ODE checkpoints"
echo "  bash run_param.sh first-run             -> Submit 1-epoch first run SLURM job"
echo "  bash run_param.sh verify                -> Run pre-flight verification only"
echo "  bash run_param.sh demo <h5_file>        -> Run quick forward/backward demo on knee slice"
echo "  bash run_param.sh reconstruct <h5_file> -> Run first knee reconstruction benchmark"
echo "  bash run_param.sh submit <data_path>    -> Submit SLURM job to cluster queue"
echo "  bash run_param.sh local <data_path>     -> Run training directly in current shell"

MODE="${1:-demo}"
DATA_PATH="${2:-}"

case "$MODE" in
    install)
        shift || true
        bash auto_install_knee.sh "$@"
        ;;
    install-all)
        shift || true
        bash auto_install_knee.sh --all "$@"
        ;;
    schedule-all)
        shift || true
        DL_JOB_ID=$(sbatch --parsable slurm/install_full_dataset.slurm "$@")
        echo "Submitted dataset install job: $DL_JOB_ID"
        BJORK_JOB_ID=$(sbatch --parsable --dependency=afterok:"$DL_JOB_ID" slurm/bjork_full_run.slurm)
        NODE_JOB_ID=$(sbatch --parsable --dependency=afterok:"$DL_JOB_ID" slurm/node_full_run.slurm)
        CMP_JOB_ID=$(sbatch --parsable --dependency=afterok:"$BJORK_JOB_ID":"$NODE_JOB_ID" slurm/compare_bjork_vs_node_full.slurm)
        echo "Scheduled BJORK full run      : $BJORK_JOB_ID (afterok:$DL_JOB_ID)"
        echo "Scheduled Neural ODE full run : $NODE_JOB_ID (afterok:$DL_JOB_ID)"
        echo "Scheduled comparison report   : $CMP_JOB_ID (afterok:$BJORK_JOB_ID:$NODE_JOB_ID)"
        ;;
    schedule-full)
        shift || true
        BJORK_JOB_ID=$(sbatch --parsable slurm/bjork_full_run.slurm "$@")
        NODE_JOB_ID=$(sbatch --parsable slurm/node_full_run.slurm "$@")
        CMP_JOB_ID=$(sbatch --parsable --dependency=afterok:"$BJORK_JOB_ID":"$NODE_JOB_ID" slurm/compare_bjork_vs_node_full.slurm "$@")
        echo "Scheduled BJORK full run      : $BJORK_JOB_ID"
        echo "Scheduled Neural ODE full run : $NODE_JOB_ID"
        echo "Scheduled comparison report   : $CMP_JOB_ID (afterok:$BJORK_JOB_ID:$NODE_JOB_ID)"
        ;;
    compare-full)
        shift || true
        sbatch slurm/compare_bjork_vs_node_full.slurm "$@"
        ;;
    first-run)
        sbatch slurm/knee_first_run.slurm "${DATA_PATH:-/scratch/$USER/fastmri_knee/multicoil_train}"
        ;;
    verify)
        python verify_setup.py
        ;;
    demo)
        if [ -n "$DATA_PATH" ]; then
            python demo.py --h5_path "$DATA_PATH" --device cuda:0
        else
            echo "Error: Please specify the path to a fastMRI knee .h5 file: bash run_param.sh demo /path/to/file.h5"
            exit 1
        fi
        ;;
    reconstruct)
        if [ -n "$DATA_PATH" ]; then
            python reconstruct_knee_sample.py --h5_path "$DATA_PATH" --out_dir ./preliminary_results --device cuda:0
        else
            echo "Error: Please specify the path to a fastMRI knee .h5 file: bash run_param.sh reconstruct /path/to/file.h5"
            exit 1
        fi
        ;;
    submit)
        sbatch submit_job.slurm "$DATA_PATH"
        ;;
    local)
        python train.py --data_path "$DATA_PATH" --save_dir ./checkpoints/local_run --epochs 30 --device cuda:0
        ;;
    *)
        echo "Unknown mode: $MODE"
        exit 1
        ;;
esac
