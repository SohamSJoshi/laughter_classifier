import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df

def inspect_data(df):
    print("First 5 rows:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn:")
    print(df.columns)
