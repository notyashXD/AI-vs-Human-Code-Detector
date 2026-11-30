"""
app.py
------
Flask backend for the AI vs Human Code Detector.
Exposes a single /analyze POST endpoint.

Start:  python app.py
"""

import os
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from feature_extractor import extract_features, features_to_vector

app = Flask(__name__)
CORS(app)  # Allow frontend (different port) to call this API

# ── Load the pre-trained model on startup ────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "model.pkl not found. Please run: python train_model.py"
    )

payload = joblib.load(MODEL_PATH)
model      = payload["model"]
classes    = list(model.classes_)  # Use model's actual class order (alphabetical)
feat_names = payload["feature_names"]
feat_imp   = payload["feature_importances"]
acc        = payload["accuracy"]

print(f"✓ Model loaded | Classes: {classes} | Accuracy: {acc*100:.1f}%")


# ── /analyze endpoint ─────────────────────────────────────────────────────────

@app.route("/analyze", methods=["POST"])
def analyze():
    """
    POST /analyze
    Body: { "code": "<code string>" }
    Returns: { label, confidence, all_scores, features, top_reasons }
    """
    data = request.get_json(force=True)
    code = data.get("code", "").strip()

    if not code:
        return jsonify({"error": "No code provided"}), 400

    if len(code) < 20:
        return jsonify({"error": "Code snippet is too short to analyze"}), 400

    # Extract features
    features = extract_features(code)
    vector   = np.array([features_to_vector(features)])

    # Predict
    probabilities = model.predict_proba(vector)[0]
    label_index   = int(np.argmax(probabilities))
    label         = classes[label_index]
    confidence    = float(probabilities[label_index])

    # All class scores
    all_scores = [
        {"label": cls, "probability": round(float(prob), 4)}
        for cls, prob in zip(classes, probabilities)
    ]
    all_scores.sort(key=lambda x: x["probability"], reverse=True)

    # Top 5 features by importance, with their values
    top_reasons = []
    for feat_info in feat_imp[:5]:
        name = feat_info["name"]
        top_reasons.append({
            "feature": name.replace("_", " ").title(),
            "value": round(features.get(name, 0), 3),
            "importance": feat_info["importance"],
        })

    return jsonify({
        "label":       label,
        "confidence":  round(confidence, 4),
        "all_scores":  all_scores,
        "features":    features,
        "top_reasons": top_reasons,
    })


# ── /stats endpoint ────────────────────────────────────────────────────────────

@app.route("/stats", methods=["GET"])
def stats():
    """Returns model metadata for the Model Stats page."""
    return jsonify({
        "accuracy":             acc,
        "classes":              classes,
        "feature_importances":  feat_imp[:10],
        "samples_per_class":    payload.get("samples_per_class", 200),
    })


# ── /health endpoint ───────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


# ── Run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
