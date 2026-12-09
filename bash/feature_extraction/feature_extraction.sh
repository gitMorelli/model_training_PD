#!/bin/bash
#SBATCH --job-name=hw_feat
#SBATCH --array=0-15%4                # 16 tasks, at most 4 running at once. MUST match NUM_TASKS below
#SBATCH --nodes=1                     # 1 node per array task
#SBATCH --cpus-per-task=32
#SBATCH --mem=124G
#SBATCH --time=06:00:00
#SBATCH --partition=shortq
#SBATCH --output=/home/a_morelli/vscode_projects/model_training/results/feature_extraction/hw_feat_%A_%a.out
#SBATCH --error=/home/a_morelli/vscode_projects/model_training/results/feature_extraction/hw_feat_%A_%a.err
# %A = array job id, %a = task id -> one log per task instead of all tasks
# overwriting the same file.
#
# Submit:            sbatch bash/feature_extraction_array.sh
# Rerun some tasks:  sbatch --array=3,7 bash/feature_extraction_array.sh
#                    (--array on the command line overrides the header; the
#                     split stays the same because NUM_TASKS does not change,
#                     and units that are already finished are skipped)

NUM_TASKS=16                          # size of the FULL array (0-15 -> 16)

# --- Environment Setup ---
PROJECT_ROOT="/home/a_morelli/vscode_projects/model_training"
ENV_PYTHON="/home/a_morelli/.conda/envs/torch_gpu/bin/python"

export KMP_DUPLICATE_LIB_OK=TRUE
# one thread per worker process: the parallelism comes from the Pool
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [ "$SLURM_ARRAY_TASK_ID" -ge "$NUM_TASKS" ]; then
    echo "task id $SLURM_ARRAY_TASK_ID >= NUM_TASKS=$NUM_TASKS: fix --array or NUM_TASKS" >&2
    exit 1
fi

cd $PROJECT_ROOT

$ENV_PYTHON -u -m src.scripts.feature_extraction_from_shard extract \
    --pattern-csv /home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_pattern_info.csv \
    --offsets-csv /home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_id_to_shard_offsets.csv \
    --root        /mnt/beegfs02/scratch/a_morelli/model_training/shards/PD/final_png_whitebg_21_07_26 \
    --grid-path   /home/a_morelli/datasets/id_lists/h5/PD_data_h5 \
    --out-dir     /home/a_morelli/models/model_training_logs/PD/feature_extraction/from_shards/09-12-26 \
    --chunk 200 \
    --num-tasks $NUM_TASKS \
    --workers 30 \
    --variants X number hand_sentences_full hand #i exclude the number_random modality because it is not relevant in feature extraction