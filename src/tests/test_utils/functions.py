import pandas as pd

def _show_columns(csv_data, show_head=True):
    columns = csv_data.columns
    for col in columns:
        #for each column show the name and an example non null value, also print the number of unique values and the number of null values
        num_unique = csv_data[col].nunique(dropna=True)
        num_null = csv_data[col].isnull().sum()
        example_value = csv_data[col].dropna().iloc[0] if not csv_data[col].dropna().empty else None
        print(f"Column: {col}, Example value: {example_value}, Unique values: {num_unique}, Null values: {num_null}")
    if show_head:
        with pd.option_context('display.max_rows', None, 'display.max_columns', None):
            print(f"Dataframe head:\n{csv_data.head()}")