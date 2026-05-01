import pandas as pd
from src.utils.paths import PROCESSED_DATA_DIR
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv(PROCESSED_DATA_DIR / "processed.csv")

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["v2"])
