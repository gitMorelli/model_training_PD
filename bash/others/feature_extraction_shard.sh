#!/bin/bash
# Submit with:   bash bash/feature_extraction_array.sh
# (this wrapper submits the array, then the merge as a dependent job)
#
# Rerun only failed/timed-out tasks, e.g. 3 and 17:
#   sbatch --array=3,17 bash/feature_extraction_array.sh --worker
# Finished units are skipped, and the split does not change because
# --num-tasks stays the same.

NUM_TASKS=32                    # total pieces of work (can exceed the number of nodes)
MAX_RUNNING=8                   # at most this many tasks at once (%N throttle)

PROJECT_ROOT="/home/a_morelli/vscode_projects/model_training"
ENV_PYTHON="/home/a_morelli/.conda/envs/torch_gpu/bin/python"
LOGS="$PROJECT_ROOT/logs"
ARGS=(
  --pattern-csv /home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_pattern_info.csv
  --offsets-csv /home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_id_to_shard_offsets.csv
  --root        /mnt/beegfs02/scratch/a_morelli/model_training/shards/PD/final_png_whitebg_21_07_26
  --grid-path   /home/a_morelli/datasets/id_lists/h5/PD_data_h5
  --out-dir     /home/a_morelli/models/model_training_logs/PD/feature_extraction/from_shards
  --chunk 200
  --num-tasks $NUM_TASKS
)

if [[ "$1" == "--worker" ]]; then
  # ---------------- one array task ----------------
  export KMP_DUPLICATE_LIB_OK=TRUE
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  cd "$PROJECT_ROOT"
  exec $ENV_PYTHON -u -m src.scripts.feature_extraction_from_index extract "${ARGS[@]}"

elif [[ "$1" == "--merge" ]]; then
  # ---------------- after all tasks ----------------
  cd "$PROJECT_ROOT"
  exec $ENV_PYTHON -u -m src.scripts.feature_extraction_from_index merge "${ARGS[@]}"

else
  # ---------------- submit ----------------
  mkdir -p "$LOGS"
  ARRAY_ID=$(sbatch --parsable \
      --job-name=hw_feat --array=0-$((NUM_TASKS - 1))%$MAX_RUNNING \
      --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=32G \
      --time=06:00:00 --partition=shortq \
      --output="$LOGS/hw_feat_%A_%a.out" --error="$LOGS/hw_feat_%A_%a.err" \
      "$0" --worker)
  MERGE_ID=$(sbatch --parsable \
      --job-name=hw_feat_merge --dependency=afterok:$ARRAY_ID \
      --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=64G \
      --time=01:00:00 --partition=shortq \
      --output="$LOGS/hw_feat_merge_%j.out" --error="$LOGS/hw_feat_merge_%j.err" \
      "$0" --merge)
  echo "array job $ARRAY_ID  ->  merge job $MERGE_ID (runs when every task succeeds)"
fi