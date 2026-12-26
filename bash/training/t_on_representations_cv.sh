#!/bin/bash
#SBATCH --job-name=t_on_repr_cv
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/train/t_on_representations_cv.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/train/t_on_representations_cv.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8              # keep n_jobs / --num_workers <= this
#SBATCH --mem=186G                      # several row levels x folds; concat at subject level is the largest matrix
#SBATCH --time=06:00:00
#SBATCH --partition=shortq

ENV_PYTHON="/home/a_morelli/.conda/envs/torch_gpu/bin/python"
export KMP_DUPLICATE_LIB_OK=TRUE
# No OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS here: with them set to 1,
# XGBoost stays on one thread even with an explicit n_jobs. The code sets the threads:
# CV workers get one thread each (n_jobs=1 per model + joblib inner_max_num_threads=1),
# the final / holdout fit uses n_jobs threads (--num_workers).

HOME_DIR="/home/a_morelli/vscode_projects/model_training"
cd $HOME_DIR
$ENV_PYTHON -u -m src.scripts.t_on_representations_cv \
    --config $HOME_DIR/configs/cross_val/runs/xgb_updated_covariates.yaml \
    --num_workers 6
