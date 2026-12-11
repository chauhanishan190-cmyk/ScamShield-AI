
import csv
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Allow large email bodies in CSV
csv.field_size_limit(10_000_000)

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "datasets" / "email_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

emails = []
labels = []

print("Reading email dataset...")

with open(DATASET_PATH, "r", encoding="utf-8", errors="replace", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        body = (row.get("body") or "").strip()
        label = (row.get("label") or "").strip()

        if not body:
            continue

        if label == "0.0":
            emails.append(body)
            labels.append("safe")
        elif label == "1.0":
            emails.append(body)
            labels.append("phishing")

print(f"Total emails loaded: {len(emails)}")

X_train, X_test, y_train, y_test = train_test_split(
    emails,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Converting emails into numerical features...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=20000,
    sublinear_tf=True
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("Training email detection model...")

model = MultinomialNB(alpha=0.5)
model.fit(X_train_vectorized, y_train)

predictions = model.predict(X_test_vectorized)

print("\n--- EMAIL MODEL RESULTS ---")
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

joblib.dump(model, MODEL_DIR / "email_model.pkl")
joblib.dump(vectorizer, MODEL_DIR / "email_vectorizer.pkl")

print("\nEmail model saved successfully!")
