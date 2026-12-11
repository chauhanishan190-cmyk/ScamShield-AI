
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
from pathlib import Path
import re

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load SMS model
sms_model = joblib.load(MODEL_DIR / "sms_model.pkl")
sms_vectorizer = joblib.load(MODEL_DIR / "sms_vectorizer.pkl")

# Load Email model
email_model = joblib.load(MODEL_DIR / "email_model.pkl")
email_vectorizer = joblib.load(MODEL_DIR / "email_vectorizer.pkl")


def explain_message(message):
    reasons = []
    text = message.lower()

    patterns = [
        (r"\b(urgent|immediately|limited time|act now|expires today)\b",
         "Uses urgent or time-pressure language."),

        (r"\b(password|otp|pin|cvv|bank details|credit card)\b",
         "Mentions sensitive credentials or financial information."),

        (r"\b(prize|winner|won|free reward|cash prize|lottery)\b",
         "Contains prize or reward-related claims."),

        (r"\b(account suspended|account blocked|verify your account)\b",
         "Uses account suspension or verification threats."),

        (r"https?://|www\.",
         "Contains a web link. Verify its destination before opening."),

        (r"\b(click here|claim now|verify now)\b",
         "Encourages immediate clicking or claiming.")
    ]

    for pattern, reason in patterns:
        if re.search(pattern, text):
            reasons.append(reason)

    if not reasons:
        reasons.append(
            "No obvious warning patterns were found by the basic explanation checks."
        )

    return reasons


def calculate_risk(probability):
    if probability < 0.30:
        return "LOW"
    elif probability < 0.65:
        return "MEDIUM"
    return "HIGH"


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "project": "ScamShield AI",
        "message": "Backend is running!",
        "status": "online"
    })


@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "backend": "working",
        "sms_model": "loaded successfully",
        "email_model": "loaded successfully",
        "explainable_ai": "enabled"
    })


@app.route("/analyze/sms", methods=["POST"])
def analyze_sms():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "Please enter an SMS message."}), 400

    transformed = sms_vectorizer.transform([message])
    prediction = sms_model.predict(transformed)[0]
    probabilities = sms_model.predict_proba(transformed)[0]

    spam_index = list(sms_model.classes_).index("spam")
    spam_probability = float(probabilities[spam_index])

    confidence = round(spam_probability * 100, 2)
    risk = calculate_risk(spam_probability)

    return jsonify({
        "message": message,
        "prediction": prediction.upper(),
        "spam_probability": confidence,
        "risk_level": risk,
        "result": "Potential spam detected" if prediction == "spam" else "No spam detected",
        "explanation": explain_message(message),
        "disclaimer": "AI predictions can be incorrect. Verify suspicious messages independently."
    })


@app.route("/analyze/email", methods=["POST"])
def analyze_email():
    data = request.get_json(silent=True) or {}
    email = data.get("message", "").strip()

    if not email:
        return jsonify({"error": "Please enter an email."}), 400

    transformed = email_vectorizer.transform([email])
    prediction = email_model.predict(transformed)[0]
    probabilities = email_model.predict_proba(transformed)[0]

    phishing_index = list(email_model.classes_).index("phishing")
    phishing_probability = float(probabilities[phishing_index])

    confidence = round(phishing_probability * 100, 2)
    risk = calculate_risk(phishing_probability)

    return jsonify({
        "message": email,
        "prediction": prediction.upper(),
        "phishing_probability": confidence,
        "risk_level": risk,
        "result": "Potential phishing detected" if prediction == "phishing" else "No phishing detected",
        "explanation": explain_message(email),
        "disclaimer": "AI predictions can be incorrect. Verify suspicious emails independently."
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
