import numpy as np
import pandas as pd
import warnings

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.utils.data_loading import return_dt_path, return_age_path

_MAP_COLUMNS = {
    'etudegp': 'one_hot',
    'profq2': 'one_hot',
    'lateralite': 'one_hot',
    'relative_age': 'normalize',
    'case_dt_dateq*': 'no_transform',
    'age_q*': 'normalize',
    'diag_park_final1_quest': 'no_transform',
}

def _force_dt_values(df_source,df_path):
    df = df_source.copy()
    load_case_dt_path = return_dt_path(df_path)
    case_dt_df = pd.read_parquet(load_case_dt_path)
    case_dt_cols = [f'case_dt_dateq{i}' for i in range(1,14)]
    case_dt_df = case_dt_df[['unique_id'] + case_dt_cols]
    #assign the case_dt values from case_dt_df to df based on unique_id
    df = df.merge(case_dt_df, on='unique_id', how='left', suffixes=('', '_from_case_dt'))
    for col in case_dt_cols:
        if col in df.columns and f'{col}_from_case_dt' in df.columns:
            df[col] = df[f'{col}_from_case_dt']
            df.drop(columns=[f'{col}_from_case_dt'], inplace=True)
    return df

def _force_age_values(df_source,df_path):
    df = df_source.copy()
    load_age_path = return_age_path(df_path)
    age_df = pd.read_parquet(load_age_path)
    age_cols = [f'age_q{i}' for i in range(1,14)]
    age_df = age_df[['ident_projet'] + age_cols]
    df['ident_projet'] = df['unique_id'].str.split('_').str[0]  # extract ident_projet from unique_id
    df = df.drop(columns=age_cols, errors='ignore')
    
    df = df.merge(age_df, on='ident_projet', how='left', validate='many_to_one')

    df.drop(columns=['ident_projet'], inplace=True)
    
    return df

def preprocess_PD_csv(df, columns, split_col='split', train_df_path=None, verbose=False):
    '''
    take col names with the naming convention used for the model conditioning
    automatically maps to which are to one hot, which to normalize, and which to keep as is
    performs the pre_processing

    if columns=[] or you have only one modality of columns the code doesn't crash but returns
    the df as is, with no ohe or scaler

    no_transform columns are copied unchanged into '_{col}_0' columns
    '''

    if train_df_path is not None: #i use the path to load the case_dt column
        df = _force_dt_values(df, train_df_path)
        print(f"[DEBUG] forced case_dt values from {train_df_path}", flush=True)

        df = _force_age_values(df, train_df_path)
        print(f"[DEBUG] forced age values from {train_df_path}", flush=True)

    ohe_cols = []
    num_cols = []
    raw_cols = []
    if columns is None:
        return df, None, None, {}
    for col in columns:
        col_type = _MAP_COLUMNS.get(col, None)
        col_list = []
        if '*' in col:
            for i in range(1, 14):
                col_list.append(col.replace('*', str(i)))
        else:
            col_list.append(col)
        if col_type == 'one_hot':
            ohe_cols.extend(col_list)
        elif col_type == 'normalize':
            num_cols.extend(col_list)
        elif col_type == 'no_transform':
            raw_cols.extend(col_list)

    df = df.copy()
    train_mask = df[split_col] == 'train'

    # ---------- One-hot encoding ----------
    ohe, ohe_mapping = None, {}
    ohe_df = pd.DataFrame(index=df.index)
    if ohe_cols:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        ohe.fit(df.loc[train_mask, ohe_cols])
        ohe_names = [f'_{col}_{i}'
                     for col, cats in zip(ohe_cols, ohe.categories_)
                     for i in range(len(cats))]
        ohe_df = pd.DataFrame(ohe.transform(df[ohe_cols]),
                              columns=ohe_names, index=df.index).astype(int)
        ohe_mapping = {f'_{col}_{i}': cat
                       for col, cats in zip(ohe_cols, ohe.categories_)
                       for i, cat in enumerate(cats)}

    # ---------- Normalization ----------
    scaler = None
    num_df = pd.DataFrame(index=df.index)
    if num_cols:
        num = df[num_cols].copy()
        for c in num_cols:
            if pd.api.types.is_datetime64_any_dtype(num[c]):
                num[c] = (num[c] - pd.Timestamp('1970-01-01')).dt.days
        scaler = StandardScaler()
        scaler.fit(num.loc[train_mask])
        num_df = pd.DataFrame(scaler.transform(num),
                              columns=[f'_{c}_0' for c in num_cols], index=df.index)

    # ---------- No transformation ----------
    raw_df = pd.DataFrame(index=df.index)
    if raw_cols:
        raw_df = df[raw_cols].copy()
        raw_df.columns = [f'_{c}_0' for c in raw_cols]

    df = pd.concat([df, ohe_df, num_df, raw_df], axis=1)
    return df, ohe, scaler, ohe_mapping
