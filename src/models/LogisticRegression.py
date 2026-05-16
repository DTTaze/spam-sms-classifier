import joblib
import pandas as pd 

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from src.data.load_data import split_data
from src.data.preprocessing import preprocess
from src.utils.paths import PROCESSED_DATA_DIR, RAW_DATA_DIR

INPUT_PATH = RAW_DATA_DIR / "raw.csv"
OUTPUT_PATH = PROCESSED_DATA_DIR / "processed.csv"

df = preprocess(INPUT_PATH, OUTPUT_PATH)

train_df, test_df = split_data(path=PROCESSED_DATA_DIR)

X = train_df["text"]
y = train_df["label"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)

model = LogisticRegression()

model.fit(X_train_vec, y_train)

y_pred = model.predict(X_val_vec)

print("Accuracy: ", accuracy_score(y_val, y_pred))

print(classification_report(y_val, y_pred))

joblib.dump(model, "src/models/LogisticRegression/model.pkl")
joblib.dump(vectorizer, "src/models/LogisticRegression/vectorizer.pkl")