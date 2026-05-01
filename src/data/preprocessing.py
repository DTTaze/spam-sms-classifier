import pandas as pd

from src.utils.text_cleaner import normalize_text

df = pd.read_csv("data/raw/raw.csv")

df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], inplace=True)

df = pd.DataFrame(df)

df["v2"] = df["v2"].apply(normalize_text)

df["v2"] = df["v2"].str.strip()

df = df[df["v2"] != ""]

df.dropna(inplace=True)

df.to_csv("data/processed/processed.csv", index=False)
