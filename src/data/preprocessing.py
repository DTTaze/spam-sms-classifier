import pandas as pd

from src.utils.text_cleaner import normalize_text


def preprocess(input_path, output_path):
    df = pd.read_csv(input_path)
    df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], inplace=True)

    df["v2"] = df["v2"].apply(normalize_text)
    df["v2"] = df["v2"].str.strip()

    df = df[df["v2"] != ""]

    df.dropna(inplace=True)

    df = df.rename(columns={"v1": "label", "v2": "text"})

    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    df.to_csv(output_path, index=False)

    return df
