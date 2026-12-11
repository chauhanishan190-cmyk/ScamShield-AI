
import csv
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "datasets" / "SMSSpamCollection"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Load dataset
messages = []
labels = []

print("Loading SMS dataset...")

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    reader = csv.reader(file, delimiter="\t")

    for row in reader:
        if len(row) >= 2:
            label = row[0].strip().lower()
            message = "\t".join(row[1:]).strip()

            if label in ("ham", "spam") and message:
                messages.append(message)
                labels.append(label)

print("Total messages:", len(messages))

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# TF-IDF conversion
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Train model
print("\nTraining SMS model...")

model = MultinomialNB(alpha=0.5)
model.fit(X_train_vectorized, y_train)

# Evaluate model
predictions = model.predict(X_test_vectorized)

print("\n========== MODEL RESULTS ==========")
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model
joblib.dump(model, MODEL_DIR / "sms_model.pkl")
joblib.dump(vectorizer, MODEL_DIR / "sms_vectorizer.pkl")

print("\nSMS model saved successfully!")
