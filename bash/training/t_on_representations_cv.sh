#!/bin/bash
#SBATCH --job-name=t_on_repr_cv
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/train/t_on_representations_cv.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/train/t_on_representations_cv.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6              # keep params["n_jobs"] <= this
#SBATCH --mem=96G                      # several row levels x folds; concat at subject level is the largest matrix
#SBATCH --time=06:00:00
#SBATCH --partition=shortq

ENV_PYTHON="/home/a_morelli/.conda/envs/torch_gpu/bin/python"
export KMP_DUPLICATE_LIB_OK=TRUE
# one BLAS/OpenMP thread per worker; parallelism comes from params["n_jobs"]
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

HOME_DIR="/home/a_morelli/vscode_projects/model_training"
cd $HOME_DIR
$ENV_PYTHON -u -m src.scripts.t_on_representations_cv \
    --num_workers 6
