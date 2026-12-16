#!/bin/bash
#SBATCH --job-name=extract_representations
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/train/extract_representations.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/train/extract_representations.err
#SBATCH --nodes=1                      # Run on a single node
#SBATCH --ntasks=1                     # Run a single task
#SBATCH --cpus-per-task=24              # Number of CPU cores per task
#SBATCH --mem=96G                      # Job memory request
#SBATCH --time=01:00:00                # Time limit hrs:min:sec
#--partition=shortq
#SBATCH --partition=gpgpuq,visuq
#SBATCH --gres=gpu:1
#--gres=gpu:h100:1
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

# --- Execution ---
# You can run the script from any location using its full path

# 1. Configuration
HOME_DIR="/home/a_morelli/vscode_projects/model_training"
# --- Hyperparameters ---

cd $HOME_DIR
# --- Execution ---
$ENV_PYTHON -m src.scripts.representation_extraction \
    --config $HOME_DIR/configs/representation_extraction/all_patches/convnext_tiny.yaml \
    --num_workers 22