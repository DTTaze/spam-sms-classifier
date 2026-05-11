import pandas as pd


def load_data(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = pd.DataFrame(df)
    return df


def split_data(path, train_ratio: float = 0.8):
    df = load_data(path / "processed.csv")

    total_len = len(df)

    train_end = int(total_len * train_ratio)

    train_df = df.iloc[:train_end]
    test_df = df.iloc[train_end:]

    return train_df, test_df
