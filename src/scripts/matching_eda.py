"""
Exploratory analysis of the case-control matching (covariate balance, age per questionnaire,
PD development, observation pattern, integrity checks).

Run from the repository root:
    python -m src.scripts.matching_eda
Outputs: <OUT_DIR>/matching_eda_summary.html, <OUT_DIR>/tables/*.csv, <OUT_DIR>/figures/*.png
"""

import datetime
import os

from src.utils.matching_eda import run_matching_eda

ID_LISTS = "/home/a_morelli/datasets/id_lists"

PATHS = {
    "training": os.path.join(ID_LISTS, "PD_training_set_20_07_26.parquet"),
    "dt": os.path.join(ID_LISTS, "dt_19_11_26.parquet"),
    "pattern": os.path.join(ID_LISTS, "pattern_dfs/pattern_df_20261204_115429.csv"),
    "unmatched": os.path.join(ID_LISTS, "final_table_for_matching_splitted_13_7_26_pre_training.parquet"),
    # age_q1..13 + relative_age + birth_date for all subjects
    "age": os.path.join(ID_LISTS, "age_df_08_12_26.parquet"),
    # only used to compute follow_up_time from date_suivi_diag1_quest (None = skip)
    "all_info": os.path.join(ID_LISTS, "final_table_with_all_info_8_7_26.csv"),
}

OUT_DIR = os.path.join("/home/a_morelli/models/model_training_logs/PD/matching_eda",
                       datetime.datetime.now().strftime("%Y%m%d_%H%M"))

if __name__ == "__main__":
    run_matching_eda(OUT_DIR, PATHS)
