import pandas as pd


def load_data(path) -> pd.DataFrame:
    df = pd.read_csv("data/processed/processed.csv")
    return df


def split_data(df: pd.DataFrame, train_ratio: float = 0.6, val_ratio: float = 0.2):
    total_len = len(df)

    train_end = int(total_len * train_ratio)
    val_end = int(total_len * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df
