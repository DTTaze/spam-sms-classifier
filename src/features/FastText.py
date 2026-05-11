from gensim.models import FastText

import pandas as pd

from src.utils.paths import PROCESSED_DATA_DIR

df = pd.read_csv(PROCESSED_DATA_DIR / "processed.csv")

df = pd.DataFrame(df)

sentences = df["v2"].apply(lambda x: x.split()).tolist()

model = FastText(sentences, vector_size=100, window=5, min_count=1, sg=1)

print(model.wv["nlp"])
