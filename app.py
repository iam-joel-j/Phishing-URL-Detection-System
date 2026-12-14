
from flask import Flask, render_template, request
from urllib.parse import urlparse
import os
import joblib
import pandas as pd

from features import extract_features

app = Flask(__name__)

MODELS_DIR = "models"
MODEL_NAME = "svm_model.pkl"  # or "gbc_model.pkl"

# Load model once when the server starts
model_path = os.path.join(MODELS_DIR, MODEL_NAME)
model = joblib.load(model_path)


# URL validation function
def is_valid_url(url):
    try:
        parsed = urlparse(url)

        return (
            parsed.scheme in ["http", "https"]
            and bool(parsed.netloc)
            and bool(parsed.hostname)
            and "." in parsed.hostname
            and " " not in url
        )

    except (ValueError, TypeError):
        return False


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    error = None

    if request.method == "POST":
        url = request.form.get("url", "").strip()

        if not url:
            error = "Please enter a URL."

        elif not is_valid_url(url):
            error = "Please enter a valid HTTP or HTTPS URL."

        else:
            try:
                # Extract features for the URL
                feats = extract_features(url)
                X = pd.DataFrame([feats])

                # Predict using the ML model
                pred = model.predict(X)[0]
                prediction = int(pred)

                # Calculate prediction confidence
                if hasattr(model, "predict_proba"):
                    confidence = float(
                        model.predict_proba(X)[0][prediction]
                    )

            except Exception:
                error = "Unable to analyze this URL. Please try again."

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        error=error
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
