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
from src.utils.data_loading import return_age_path,return_dt_path, return_pattern_df_path, return_censoring_dt_path

ID_LISTS = "/home/a_morelli/datasets/id_lists"

PATHS = {
    "training": os.path.join(ID_LISTS, "PD_training_set_20_07_26.parquet"),
    "unmatched": os.path.join(ID_LISTS, "final_table_for_matching_splitted_13_7_26_pre_training.parquet"),
}

PATHS["dt"] = return_dt_path(PATHS["training"])
PATHS["age"] = return_age_path(PATHS["training"])
PATHS["pattern"] = return_pattern_df_path(PATHS["training"])
PATHS["censoring"] = return_censoring_dt_path(PATHS["training"])  # case's diagnosis date per set member
# whole cohort: covariates of the unmatched subjects + exclusion flags (aexclure, cas_prev_dg1, rempli_seul*)
PATHS["all_info"] = os.path.join(ID_LISTS, "final_table_with_all_info_8_7_26.csv")

# "case_dt" (default, dt file) or "censoring_dt" (calendar time relative to the case's diagnosis date)
TIME_AXIS = "case_dt"

OUT_DIR = os.path.join("/home/a_morelli/vscode_projects/model_training/results/eda", TIME_AXIS)
os.makedirs(OUT_DIR, exist_ok=True)

if __name__ == "__main__":
    run_matching_eda(OUT_DIR, PATHS, time_axis=TIME_AXIS)
