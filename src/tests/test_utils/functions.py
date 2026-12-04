import pandas as pd

def _show_columns(csv_data):
    columns = csv_data.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(f"Dataframe head:\n{csv_data.head()}")