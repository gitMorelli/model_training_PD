#!/bin/bash
#SBATCH --job-name=DL_post_hoc_comparisons
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/comparisons/post_hoc_comparisons.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/comparisons/post_hoc_comparisons.err
#SBATCH --nodes=1                      # Run on a single node
#SBATCH --ntasks=1                     # Run a single task
#SBATCH --cpus-per-task=4              # Number of CPU cores per task
#SBATCH --mem=8G                      # Job memory request
#SBATCH --time=01:00:00                # Time limit hrs:min:sec
#SBATCH --partition=shortq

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
$ENV_PYTHON -u -m src.scripts.compare_models_results \
    --comparison_dir /home/a_morelli/models/model_training_logs/PD/comparisons_DL/24_12_26 \
    --modality X_window+digit_window+text_window \
    --split val \
    --axis censoring_dt \
    --threshold youden \
    --metric roc_auc \
    --upperbound 0 \
    --band simultaneous \
    --t_min=-inf \
    --t_max 0.0 \
    --effect_window early -10 -5 \
    --effect_window intermediate -5 -3 \
    --effect_window late -3 0 \
    --score_window -5 0 \
    --out_dir /home/a_morelli/vscode_projects/model_training/results/comparisons/24_12_26 \
    --relative
