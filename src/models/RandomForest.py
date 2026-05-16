from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.data.load_data import split_data
from src.data.preprocessing import preprocess
from src.utils.paths import PROCESSED_DATA_DIR, RAW_DATA_DIR


INPUT_PATH = RAW_DATA_DIR / "raw.csv"
OUTPUT_PATH = PROCESSED_DATA_DIR / "processed.csv"

df = preprocess(INPUT_PATH, OUTPUT_PATH)

train_df, test_df = split_data(path=PROCESSED_DATA_DIR)

X_train, X_val, y_train, y_val = train_test_split(
    train_df["text"], train_df["label"], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_val)

model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

acc = accuracy_score(y_val, y_pred)

print(acc)