#!/bin/bash
#SBATCH --job-name=check_thresholds
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --partition=shortq
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/feature_extraction/test/check_thresholds.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/feature_extraction/test/check_thresholds.err

PROJECT_ROOT="/home/a_morelli/vscode_projects/model_training"
ENV_PYTHON="/home/a_morelli/.conda/envs/torch_gpu/bin/python"

export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

cd "$PROJECT_ROOT"
OUT=/home/a_morelli/vscode_projects/model_training/results/tests/check_thresholds

for V in X number hand_sentences_full hand; do
    echo "=== $V"
    $ENV_PYTHON -u -m src.utils.handwriting_features.tests.check_cell_thresholds \
        --pattern-csv /home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_pattern_info.csv \
        --offsets-csv /home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_id_to_shard_offsets.csv \
        --root        /mnt/beegfs02/scratch/a_morelli/model_training/shards/PD/final_png_whitebg_21_07_26 \
        --grid-path   /home/a_morelli/datasets/id_lists/h5/PD_data_h5 \
        --variants "$V" \
        --n 400 \
        --dark-ink \
        --out "$OUT/$V" \
        --min-ink-pixels 56 \
        --min-component-area 8 
done