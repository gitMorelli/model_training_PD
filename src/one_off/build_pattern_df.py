
'''
This script creates a dataframe which has a row for each id, modality, wave combination 
it saves the dataframe with a timestamp and an additional file which specifies the source files used for creating it

Each row contains: 
- unique_id: the unique id of the sample XX_YY format
- case_control: True or False, whether the sample is a case or control
- case_id: id of the corresponding case
- q: the wave: 1 to 13
- rempli: True if the questionnaire was filled out, False if not
- grid: True if the questionnaire is available after censoring 
- rempli_seul: True if the questionnaire was filled by the person, False if not (supposed True for all q before q12, subjects withrepliseulq11==0 where excluded)
- mod: the modality of the sample with the names in the format of the shards (hand_sentences_full, hand, X, number, number_random)
- num_chunks: number of chunks available in the grid file, 0 if not available
- avail: 1 if the sample is in the shard and has num_chunks>0, 0 if not
- case_dt: time before diagnosis corresponding to the observation
- num_to_use: number of chunks to use for the sample
- rempli_seul_case, rempli_case, grid_case, num_chunks_case, avail_case, case_dt_case, num_to_use_case -> corresponding values for the case. case_dt is takn as the time before diagnosis of the matched questionnaire for the case
- num_intersection: number of chunks available in the intersection of the sample and the case (i.e. the minimum), 0 if not in intersection
    will be always num_to_use if the sample is a case, since it will be the same as the case
'''
import json
import os

import pandas as pd
import numpy as np
from datetime import datetime, timezone
from src.utils.data_loading.absolute_path_helpers import return_dt_path

def main():
    #generate timestamp 
    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y%m%d_%H%M%S")     # '20261202_172400', handy in filenames

    path_dict = {
        'load_avail_files_path': "/home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_pattern_info.csv",
        'load_PD_data_path': "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet",
        'load_case_dt_path': None,
        'save_pattern_df_path': f"/home/a_morelli/datasets/id_lists/pattern_dfs/pattern_df_{timestamp}.csv"
    }
    #load the folder with the files actually in the shards
    df = pd.read_csv(path_dict['load_avail_files_path'])
    #rename cols
    df.rename(columns={'modality':'mod'}, inplace=True)
    df.rename(columns={'rempli_avail':'rempli'}, inplace=True)
    df.rename(columns={'grid_avail':'grid'}, inplace=True)
    #filter only the columns we need
    df = df[['unique_id','q','mod','rempli','grid','avail','decode_error','num_chunks']]
    #get the unique values of the modalities
    modalities = df['mod'].unique()
    qs = np.arange(1, 14)
    print(f"Modalities: {modalities}")
    df['q'] = df['q'].astype(int)

    #load the folder with the PD training data
    train_df = pd.read_parquet(path_dict['load_PD_data_path'])
    #filter only the columns we need
    train_df = train_df[['unique_id','case_control','split', 'last_avail_q','diag_park_final1_quest','rempli_seulq12',
                         'grid_pattern','rempli_pattern']]
    train_df['last_avail_q'] = train_df['last_avail_q'].astype(int)

    #load the folder with the questionnaire times
    path_dict['load_case_dt_path'] = return_dt_path(path_dict['load_PD_data_path'])
    case_dt_df = pd.read_parquet(path_dict['load_case_dt_path'])
    case_dt_cols = [f'case_dt_dateq{i}' for i in range(1,14)]
    case_dt_df = case_dt_df[['unique_id','case_id',] + case_dt_cols]

    #add rows for the q and mod combinations that are missing, retrieving the pattern values from the train_df
    df = add_missing_combinations(df,train_df,qs,modalities)

    #add rempli_seul column based on the train_df
    df = add_rempliseul(df,train_df)

    #add case_control, last_avail_q columns
    df = df.merge(
        train_df[['unique_id', 'last_avail_q', 'case_control']].drop_duplicates('unique_id'),
        on='unique_id',
        how='left',
        validate='many_to_one',
    )

    #add case_id for each row
    df = add_case_id_columns(df)

    #add the case_dt values
    df = add_case_dt(df,case_dt_df, case_dt_cols)

    #compute the num_to_use variable (actually keeps num_chunks only for avail==1 and rempli==1)
    df = compute_num_to_use(df)

    #create and set the _case columns for each row based on the case_id
    df = add_case_columns(df)

    #compute the number of chunks in the intersection of the sample and the case
    df['num_intersection'] = np.minimum(df['num_to_use'], df['num_to_use_case'])

    #validity checks (and maybe add unit tests)
    checks(df)

    #save the resulting dataframe
    save_df(df, path_dict)

    return df

def add_case_id_columns(df_source):
    df_old = df_source.copy()
    df = df_source.copy()

    df['group'] = df['unique_id'].str.split('_').str[1]
    #keep only one row per unique_id
    df=df.drop_duplicates(subset=['unique_id'])
    
    # group -> unique_id of the case (case_control == 1) in that group
    case_map = df.loc[df['case_control'] == 1].set_index('group')['unique_id']

    # give every control row its group's case id (and each case its own id); 
    df['case_id'] = df['group'].map(case_map)

    #merge the case_id column back to the original dataframe
    df = df_old.merge(df[['unique_id', 'case_id']], on='unique_id', how='left', validate='many_to_one')
    return df

def save_df(df,path_dict):
    out_path = path_dict['save_pattern_df_path']
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    #save the dataframe to a csv file
    df.to_csv(out_path, index=False)
    print(f"Saved dataframe to {out_path}")

    #save the path_dict to a json file
    json_path = os.path.splitext(out_path)[0] + "_source_files.json"
    with open(json_path, 'w') as f:
        json.dump(path_dict, f, indent=4)
    print(f"Saved source files to {json_path}")
    



def checks(df):
    ## check that last_avail_q is before diagnosis for each case ##
    case_rows = df[df['case_control'] == True]
    #filter only the rows with num_to_use>0 and q<=last_avail_q
    case_rows = case_rows[(case_rows['num_to_use'] > 0) & (case_rows['q'] <= case_rows['last_avail_q'])]
    #keep only the row with the maximum q for each case_id
    case_rows = case_rows.loc[case_rows.groupby('case_id')['q'].idxmax()]
    print(f"Number of case rows: {len(case_rows)}")
    #check that the case_dt is not negative for each case row
    if (case_rows['case_dt'] >= 0).any():
        print("[ERROR] Some case rows have positive case_dt values, which is not valid.")

    ## show nans statistics for the dataframe ##
    nan_stats = df.isna().sum()
    print("NaN statistics for the dataframe:")
    print(nan_stats)

    ##show overview of the dataframe##
    print("Overview of the dataframe:")
    print(df.info())

def compute_num_to_use(df: pd.DataFrame) -> pd.DataFrame:
    """Number of chunks to use per sample.

    A sample is usable only if it is both available and filled.
    Available but not filled is suspicious, so it is excluded too.
    """
    df = df.copy()  # don't silently mutate the caller's frame

    usable = (
        df["avail"].fillna(0).astype(bool)
        & df["rempli"].fillna(0).astype(bool)
    )
    df["num_to_use"] = df["num_chunks"].where(usable, 0)

    return df

def add_case_columns(df_source):
    df = df_source.copy()

    cols = ['rempli_seul', 'rempli', 'grid', 'num_chunks', 'avail', 'case_dt', 'num_to_use']

    case_vals = (
        df[['unique_id', 'q', 'mod'] + cols]
        .rename(columns={'unique_id': 'case_id', **{c: f'{c}_case' for c in cols}})
    )

    df = df.merge(
        case_vals,
        on=['case_id', 'q', 'mod'],
        how='left',
        validate='many_to_one',
    )

    return df

def add_case_dt(df_source,case_dt_df, case_dt_cols):
    df = df_source.copy()
    case_dt_long = case_dt_df.melt(
        id_vars='unique_id',
        value_vars=case_dt_cols,
        var_name='q',
        value_name='case_dt',
    )
    # 'case_dt_dateq12' -> 12
    case_dt_long['q'] = case_dt_long['q'].str.extract(r'q(\d+)$', expand=False).astype(int)

    df = df.merge(
        case_dt_long,
        on=['unique_id', 'q'],
        how='left',
        validate='many_to_one',
    )
    return df

def add_rempliseul(df_source,train_df):
    df = df_source.copy()
    # True for 0 / 0.0 / False / "0" / "false"; NaN is not treated as 0
    is_zero = (
        train_df['rempli_seulq12']
        .astype(str).str.strip().str.lower()
        .isin(['0', '0.0', 'false'])
    )
    ids_zero = train_df.loc[is_zero, 'unique_id']

    df['rempli_seul'] = 1
    df.loc[df['q'].eq(12) & df['unique_id'].isin(ids_zero), 'rempli_seul'] = 0
    return df

def add_missing_combinations(df_source,train_df,qs,modalities):
    df = df_source.copy()
    missing_ids = set(df['unique_id']) - set(train_df['unique_id'])
    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} unique_id(s) in df are not in train_df, "
            f"e.g. {sorted(missing_ids)[:10]}"
        )

    # 1. Every (unique_id, q, mod) combination
    full = pd.MultiIndex.from_product(
        [train_df['unique_id'].unique(), qs, modalities],
        names=['unique_id', 'q', 'mod']
    ).to_frame(index=False)

    # 2. Keep only the combinations not already in df
    missing = (
        full.merge(df[['unique_id', 'q', 'mod']].drop_duplicates(),
                how='left', indicator=True)
            .query("_merge == 'left_only'")
            .drop(columns='_merge')
    )

    # 3. Turn the 13-char patterns into one row per (unique_id, q)
    pat = train_df[['unique_id', 'rempli_pattern', 'grid_pattern']].drop_duplicates('unique_id')
    pat_long = pd.DataFrame({
        'unique_id': np.repeat(pat['unique_id'].to_numpy(), 13),
        'q': np.tile(qs, len(pat)),
    })
    for col in ['rempli', 'grid']:
        s = pat[f'{col}_pattern'].astype(str).str.zfill(13)  # puts back leading zeros if stored as int
        assert s.str.len().eq(13).all(), f"{col}_pattern has values not of length 13"
        pat_long[col] = [c == '1' for p in s for c in p]      # position i -> q = i+1

    # 4. Fill the remaining columns of the new rows
    missing = missing.merge(pat_long, on=['unique_id', 'q'], how='left')
    missing['avail'] = False
    missing['decode_error'] = np.nan
    missing['num_chunks'] = 0

    # 5. Append to df and sort
    df = (
        pd.concat([df, missing[df.columns]], ignore_index=True)
        .sort_values(['unique_id', 'mod', 'q'])
        .reset_index(drop=True)
    )


    return df

if __name__ == "__main__":
    main()