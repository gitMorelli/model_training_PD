"""
Configuration for the matching / observation-pattern EDA.

Everything that depends on file names or column names lives here, so the analysis
modules never hard-code them. Edit `DEFAULT_PATHS` (or pass your own dict to
`run_matching_eda`) and, if a column is named differently in your files, the
corresponding entry below.
"""

QS = list(range(1, 14))                     # questionnaire waves q1..q13
CSV_ENCODINGS = ["utf-8", "cp1252"]         # tried in order when reading a CSV

DEFAULT_PATHS = {
    # ---- training (matched) subjects ----
    "training": "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet",
    "dt": "/home/a_morelli/datasets/id_lists/dt_19_11_26.parquet",
    "pattern": "/home/a_morelli/datasets/id_lists/pattern_dfs/pattern_df_20261204_115429.csv",
    # ---- all subjects / subjects not selected in matching ----
    "unmatched": "/home/a_morelli/datasets/id_lists/final_table_for_matching_splitted_13_7_26_pre_training.parquet",
    # age_q1..13 plus relative_age, birth_date and follow_up_time for every subject (matched + unmatched)
    "age": "/home/a_morelli/datasets/id_lists/age_df_08_12_26.parquet",
    # per unique_id: date_suivi_diag1_quest = the CASE's diagnosis date, for every member of the set
    "censoring": "/home/a_morelli/datasets/id_lists/censoring_dt_df/dt_11_12_26.parquet",
    # whole cohort: covariates of the unmatched subjects (absent from the unmatched file) and the
    # exclusion flags for the cohort-selection statistics. None = skip both.
    "all_info": "/home/a_morelli/datasets/id_lists/final_table_with_all_info_8_7_26.csv",
}

# ---- id columns ----
UID = "unique_id"          # XXX_YYY  (ident_projet _ matched-set id)
PID = "ident_projet"       # subject id
SET = "set_id"             # derived: YYY part of unique_id

# ---- training-file columns ----
SPLIT = "split"
CASE = "case_control"      # 1 = the case of the set, 0 = control
PD = "diag_park_final1_quest"
AT_LEAST = "at_least_warning"
AGE_DX = "age_at_d"                         # dt file: the CASE's age at diagnosis (same for the whole set)
AGE_CENSOR = "age_at_date_suivi_diagnosis"  # dt file: the subject's own age at censoring
INDEX_DATE = "date_suivi_diag1_quest"       # censoring file: the case's diagnosis date (index date)
AGE_AT_INDEX = "age_at_index"               # derived: (INDEX_DATE - birth_date), each member's own age
FU_AFTER_INDEX = "years_followed_after_index"  # derived: AGE_CENSOR - AGE_AT_INDEX
DT_COLS = [f"case_dt_dateq{q}" for q in QS]   # dt file: years from the case's diagnosis (<0 = before)
CENSORING_DT_COLS = [f"censoring_dt_dateq{q}" for q in QS]  # censoring file: years BEFORE the case's
                                                            # diagnosis date (>0 = before), calendar-aligned

# Time axis used for "before diagnosis" and "years before diagnosis" everywhere in the analysis:
#   "case_dt"      dt file (default; what the training code uses)
#   "censoring_dt" censoring file, sign flipped so that < 0 = before the case's diagnosis date
TIME_AXES = ("case_dt", "censoring_dt")
DEFAULT_TIME_AXIS = "case_dt"
AGE_COLS = [f"age_q{q}" for q in QS]          # age file

# ---- pattern-file columns: first name found is used ----
PATTERN_ALIASES = {
    "mod": ["modality", "mod"],
    "rempli": ["rempli_avail", "rempli"],
    "grid": ["grid_avail", "grid"],
    "avail": ["avail"],
    "num_chunks": ["num_chunks"],        # optional
}
MODALITIES_EXCLUDE = ["number_random"]   # equivalent to `number`

# ---- covariates ----
# value 9 (and NaN) means missing for these columns only. relative_age and follow_up_time
# are continuous, so a 9 there is a real value and is NOT recoded.
MISSING_CODE = 9
MISSING9_COLS = ["etudegp", "profq2", "actprofq2", "lateralite", "rempli_seulq11", "rempli_seulq12"]

CATEGORICAL_COVARIATES = ["etudegp", "profq2", "actprofq2", "lateralite", "rempli_seulq11", "rempli_seulq12"]
CONTINUOUS_COVARIATES = ["relative_age", "follow_up_time", "birth_year", "age_q1"]
MATCHING_VARIABLES = ["etudegp", "profq2", "relative_age"]   # exact / exact / +-1 year
AGREEMENT_INFO_VARIABLES = ["lateralite", "actprofq2"]      # not matched on; agreement reported for info
RELATIVE_AGE_TOLERANCE = 1.0

# ---- final_table_with_all_info ----
# covariates taken from it (preprocessed as for the matched files: profq2 "ENE..." -> 1, NaN -> 9,
# other -> 0; the others NaN -> 9) where the training / unmatched files do not have them
ALL_INFO_COVARIATES = ["profq2", "actprofq2", "etudegp", "lateralite", "rempli_seulq11", "rempli_seulq12"]
EXCLUDE_COL = "aexclure"          # 1 = excluded at the first selection step
PREVALENT_COL = "cas_prev_dg1"    # 1 = prevalent PD case (expected to be excluded by aexclure)
ALL_INFO_PD_COLS = ["diag_park_final1_quest"]   # PD status in all_info (first found); optional
# True: the pre-matching pool keeps only subjects eligible for matching, i.e. leaves out unmatched-file
# subjects with aexclure == 1 or meeting the filling rule (they are in that file but were never
# considered for matching). False: every subject of the unmatched file is a potential control.
POOL_ELIGIBLE_ONLY = True

# covariates read from the age file (fill the pre-matching pool, checked against the training file)
AGE_FILE_COVARIATES = ["relative_age", "birth_date", "follow_up_time"]

# ---- analysis settings ----
SMD_THRESHOLD = 0.1
TBD_BINS = [0, 2, 5, 10, 15, 20, 30, 100]      # years before diagnosis (prodromal coverage)
HEATMAP_MAX_ROWS = 2500                         # controls are sub-sampled above this
TOP_PATTERNS = 15
SEED = 0
SPLITS = ["all", "train", "val", "test"]

# ---- plot colours (reference categorical palette, first three slots: validated all-pairs) ----
COLORS = {
    "case": "#257de0",          # slot 1 blue
    "pool_control": "#f47230",  # slot 2 orange  (before matching: every potential control)
    "control": "#00b894",       # slot 3 aqua    (after matching: matched controls, set-weighted)
}
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
MUTED = "#666666"
GRID = "#e3e3e3"
SEQ_CMAP = ["#f2f2f2", "#cfe0f6", "#7fb0ea", "#257de0"]   # 4 ordered observation states
