#!/bin/bash
#SBATCH --job-name=hw_feat_merge
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=124G                    # holds the whole CSV + all features in memory
#SBATCH --time=01:00:00
#SBATCH --partition=shortq
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/feature_extraction/merge.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/feature_extraction/merge.err
#
# Run after every array task has finished:
#   sbatch bash/feature_extraction_merge.sh
# or queue it right away so it starts by itself when the array succeeds:
#   sbatch --dependency=afterok:<ARRAY_JOB_ID> --kill-on-invalid-dep=yes bash/feature_extraction_merge.sh
# It exits with an error (and writes nothing) if any unit is still missing.

# Usage:
# check that every job completed -> sacct -j 6507814 -X --format=JobID%20,State,ExitCode,Elapsed
# If any show FAILED or TIMEOUT, rerun only those tasks first, for example sbatch --array=3,7 bash/feature_extraction_array.sh, and merge when they're done.
# You can't merge too early by mistake. If any unit is still missing, the merge stops with an error and writes nothing.

PROJECT_ROOT="/home/a_morelli/vscode_projects/model_training"
ENV_PYTHON="/home/a_morelli/.conda/envs/torch_gpu/bin/python"
export KMP_DUPLICATE_LIB_OK=TRUE

cd $PROJECT_ROOT

# same paths as in feature_extraction_array.sh
$ENV_PYTHON -u -m src.scripts.feature_extraction_from_shard merge \
    --pattern-csv /home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_pattern_info.csv \
    --offsets-csv /home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_id_to_shard_offsets.csv \
    --root        /mnt/beegfs02/scratch/a_morelli/model_training/shards/PD/final_png_whitebg_21_07_26 \
    --grid-path   /home/a_morelli/datasets/id_lists/h5/PD_data_h5 \
    --out-dir     /home/a_morelli/models/model_training_logs/PD/feature_extraction/from_shards/09-12-26 \
    --variants X number hand_sentences_full hand
