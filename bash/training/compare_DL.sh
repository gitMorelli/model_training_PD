#!/bin/bash
#SBATCH --job-name=compare_DL
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/comparisons/compare_DL.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/comparisons/compare_DL.err
#SBATCH --nodes=1                      # Run on a single node
#SBATCH --ntasks=1                     # Run a single task
#SBATCH --cpus-per-task=16             # Number of CPU cores per task
#SBATCH --mem=86G                      # Job memory request
#SBATCH --time=02:00:00                # Time limit hrs:min:sec
#SBATCH --partition=gpgpuq,visuq
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu01
#,gpu02,gpu04

# --- Environment Setup ---
#source ~/anaconda3/etc/profile.d/conda.sh
#conda activate yolo_env
ENV_PYTHON="/home/a_morelli/.conda/envs/torch_gpu/bin/python"

# Add this line to resolve the libiomp5 conflict
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1  
#export MALLOC_ARENA_MAX=2
#export LD_PRELOAD=/home/a_morelli/.conda/envs/torch_gpu/lib/libjemalloc.so

# --- Execution ---
# You can run the script from any location using its full path

# 1. Configuration
HOME_DIR="/home/a_morelli/vscode_projects/model_training"
# --- Hyperparameters ---

cd $HOME_DIR
# --- Execution ---
$ENV_PYTHON -m src.scripts.compare_DL_models \
    --num_workers 14 \
    --comparison_dir /home/a_morelli/models/model_training_logs/PD/comparisons_DL/17_12_26 \
    --configs_folder /home/a_morelli/vscode_projects/model_training/configs/comparison_DL \
    --parallel_run 1

echo "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
nvidia-smi --query-gpu=name,memory.total --format=csv