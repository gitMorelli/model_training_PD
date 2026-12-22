#!/bin/bash
#SBATCH --job-name=time_series_analysis
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/time_series_analysis.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/time_series_analysis.err
#SBATCH --nodes=1                      # Run on a single node
#SBATCH --ntasks=1                     # Run a single task
#SBATCH --cpus-per-task=8              # Number of CPU cores per task
#SBATCH --mem=8G                      # Job memory request
#SBATCH --time=02:00:00                # Time limit hrs:min:sec
#SBATCH --partition=shortq
#--partition=visuq,gpgpuq
#--gres=gpu:1
#--gres=gpu:a100:1
#--gres=gpu:v100:1
#--gres=gpu:p40:1
#--nodelist=gpu04
#--gres=gpu:t4:1

# --- Environment Setup ---
#source ~/anaconda3/etc/profile.d/conda.sh
#conda activate yolo_env
ENV_PYTHON="/home/a_morelli/.conda/envs/torch_gpu/bin/python"

# Add this line to resolve the libiomp5 conflict
export KMP_DUPLICATE_LIB_OK=TRUE

# --- Execution ---
# You can run the script from any location using its full path

# 1. Configuration
HOME_DIR="/home/a_morelli/vscode_projects/model_training"
# --- Hyperparameters ---

cd $HOME_DIR
# --- Execution ---
$ENV_PYTHON -u -m src.scripts.time_series_analysis \
    --config_path $HOME_DIR/configs/time_series_analysis/DL/test/p3_v3.yaml \