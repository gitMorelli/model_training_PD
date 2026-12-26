#!/bin/bash
#SBATCH --job-name=cf_deepscm
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/evaluation/deepscm_counterfactuals.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/evaluation/deepscm_counterfactuals.err
#SBATCH --nodes=1                      # Run on a single node
#SBATCH --ntasks=1                     # Run a single task
#SBATCH --cpus-per-task=12              # Number of CPU cores per task
#SBATCH --mem=32G                      # Job memory request
#SBATCH --time=02:00:00                # Time limit hrs:min:sec
#--partition=shortq
#SBATCH --partition=visuq,gpgpuq
#SBATCH --gres=gpu:1
#--gres=gpu:h100:1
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
# Usage: sbatch bash/deepscm/run_counterfactuals.sh <version> [other options]
#   sbatch bash/deepscm/run_counterfactuals.sh 1
#   sbatch bash/deepscm/run_counterfactuals.sh 1 --split test --save_images
#   sbatch bash/deepscm/run_counterfactuals.sh 1 --ids A6K2W8Y9_0001 A8I0J0Q5_0001
VERSION=${1:?"give the version number of the run, e.g. sbatch bash/deepscm/run_counterfactuals.sh 1"}
shift
$ENV_PYTHON -m src.scripts.deepscm.run_counterfactuals \
    --version $VERSION \
    --num_workers 10 \
    "$@"
