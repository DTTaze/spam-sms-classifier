import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd

file_path = "spam.csv"

df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "uciml/sms-spam-collection-dataset",
    file_path,
    pandas_kwargs={"encoding": "latin-1"},
)

df = pd.DataFrame(df)

df.to_csv("data/raw/raw.csv", index=False)
