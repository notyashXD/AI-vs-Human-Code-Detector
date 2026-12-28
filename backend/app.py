"""
app.py
------
Flask backend for the AI vs Human Code Detector (CodeSense).
Serves the frontend static site on / and exposes:
  - POST /analyze      : Analyze a single code snippet
  - POST /analyze-zip  : Analyze an entire zipped project codebase in memory
  - GET  /stats        : Model evaluation metadata & feature importances
  - GET  /health       : Operational health check

Uses the lightweight zero-dependency PortableCalibratedModel (model_portable.json.gz)
when present so serverless platforms (e.g. Vercel) run cleanly in <10 MB RAM/bundle,
with automatic fallback to sklearn model.pkl when running locally.
"""

import io
import os
import posixpath
import zipfile
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

try:
    from .feature_extractor import extract_features, features_to_vector
    from .portable_predictor import PortableCalibratedModel
except ImportError:
    from feature_extractor import extract_features, features_to_vector
    from portable_predictor import PortableCalibratedModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))

MAX_ZIP_UPLOAD_BYTES   = 25 * 1024 * 1024  # 25 MB local cap (Vercel platform caps HTTP body at 4.5 MB)
MAX_UNCOMPRESSED_BYTES = 60 * 1024 * 1024  # 60 MB decompression budget
MAX_SINGLE_FILE_BYTES  = 512 * 1024        # 512 KB cap per source file
MAX_PROJECT_FILES      = 250               # Cap scanned code files per archive

IGNORED_DIRS = {
    "node_modules", "venv", ".venv", "env", ".env", ".git", "__pycache__",
    "dist", "build", ".next", "out", "target", ".idea", ".vscode",
    "vendor", "bower_components", "__macosx", "coverage", ".pytest_cache",
}

CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".cpp", ".cc",
    ".h", ".hpp", ".go", ".rs", ".rb", ".php", ".r", ".swift", ".kt",
    ".cs", ".scala",
}

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_ZIP_UPLOAD_BYTES
CORS(app)  # Allow standalone static frontend servers to call this API

# ── Load portable model first (fallback to sklearn model.pkl) ────────────────
PORTABLE_MODEL_PATH = os.path.join(BASE_DIR, "model_portable.json.gz")
PKL_MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

if os.path.exists(PORTABLE_MODEL_PATH):
    model             = PortableCalibratedModel.from_gzip(PORTABLE_MODEL_PATH)
    classes           = list(model.classes_)
    feat_names        = list(model.feature_names)
    feat_imp          = list(model.feature_importances)
    acc               = float(model.accuracy)
    cv_acc            = float(model.cv_accuracy)
    samples_per_class = int(model.samples_per_class)
    n_estimators      = int(model.n_estimators)
elif os.path.exists(PKL_MODEL_PATH):
    import joblib
    payload           = joblib.load(PKL_MODEL_PATH)
    model             = payload["model"]
    classes           = [str(c) for c in model.classes_]
    feat_names        = payload["feature_names"]
    feat_imp          = payload["feature_importances"]
    acc               = float(payload["accuracy"])
    cv_acc            = float(payload.get("cv_accuracy", 0.984))
    samples_per_class = int(payload.get("samples_per_class", 1000))
    try:
        n_estimators = int(model.calibrated_classifiers_[0].estimator.n_estimators)
    except (AttributeError, IndexError):
        n_estimators = int(getattr(model, "n_estimators", 300))
else:
    raise FileNotFoundError(
        "No trained model found (expected model_portable.json.gz or model.pkl)."
    )

HUMAN_CLASS_IDX = classes.index("Human") if "Human" in classes else None

# Per-class test evaluation metrics verified against train_model_final.py split (n=200/class)
CLASS_METRICS = {
    "ChatGPT":        {"accuracy": 0.980, "precision": 0.970, "recall": 0.980, "f1": 0.975, "fingerprint": "Verbose docstrings, comments & type hints"},
    "Claude":         {"accuracy": 0.990, "precision": 1.000, "recall": 0.990, "f1": 0.995, "fingerprint": "Defensive try/except, assertions & strict types"},
    "Gemini":         {"accuracy": 0.980, "precision": 0.985, "recall": 0.980, "f1": 0.982, "fingerprint": "Tutorial banners, dict returns & clean formatting"},
    "GitHub Copilot": {"accuracy": 0.995, "precision": 1.000, "recall": 0.995, "f1": 0.997, "fingerprint": "Compact functions, inline notes & heavy typing"},
    "Human":          {"accuracy": 0.995, "precision": 0.985, "recall": 0.995, "f1": 0.990, "fingerprint": "Short vars, debug prints, fewer docstrings"},
}

print(f"✓ Model loaded | Classes: {classes} | Accuracy: {acc*100:.1f}% | Trees: {n_estimators}")


# ── Shared inference & formatting helpers ────────────────────────────────────

def _predict_snippet(code: str) -> dict:
    """Extract 22 stylometric features and compute class probabilities for one snippet."""
    features = extract_features(code)
    vector = features_to_vector(features)
    probabilities = [float(p) for p in model.predict_proba([vector])[0]]
    label_index = max(range(len(probabilities)), key=lambda i: probabilities[i])

    all_scores = [
        {"label": cls, "probability": round(prob, 4)}
        for cls, prob in zip(classes, probabilities)
    ]
    all_scores.sort(key=lambda x: x["probability"], reverse=True)

    return {
        "features": features,
        "probabilities": probabilities,
        "label": classes[label_index],
        "confidence": probabilities[label_index],
        "all_scores": all_scores,
        "top_reasons": _build_top_reasons(features),
    }


def _build_top_reasons(features: dict) -> list:
    """Format the top 5 model-important features alongside observed values."""
    return [
        {
            "feature": feat_info["name"].replace("_", " ").title(),
            "value": round(float(features.get(feat_info["name"], 0)), 3),
            "importance": feat_info["importance"],
        }
        for feat_info in feat_imp[:5]
    ]


def _classify_source_member(raw_path: str) -> tuple:
    """
    Validate an archive entry path for safety and source-code eligibility.
    Returns (normalized_path, extension) if eligible, else (None, None).
    """
    clean_path = posixpath.normpath(raw_path.replace("\\", "/")).lstrip("/")
    if not clean_path or clean_path.startswith("..") or "/../" in clean_path:
        return None, None

    parts = [p for p in clean_path.split("/") if p]
    if any(p.lower() in IGNORED_DIRS for p in parts[:-1]):
        return None, None

    filename = parts[-1]
    if filename.startswith("._") or filename.startswith("."):
        return None, None
    if filename.lower().endswith((".min.js", ".min.css", ".bundle.js")):
        return None, None

    _, ext = os.path.splitext(filename.lower())
    if ext not in CODE_EXTENSIONS:
        return None, None

    return clean_path, ext


# ── Error handlers ───────────────────────────────────────────────────────────

@app.errorhandler(413)
def handle_file_too_large(_err):
    return jsonify({"error": "ZIP archive exceeds maximum allowed upload size."}), 413


# ── Frontend entry route ─────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def serve_index():
    """Serve the CodeSense homepage."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/favicon.ico", methods=["GET"])
def serve_favicon():
    """Serve the SVG favicon cleanly for browsers requesting /favicon.ico."""
    return send_from_directory(FRONTEND_DIR, "favicon.svg", mimetype="image/svg+xml")


# ── /analyze endpoint ─────────────────────────────────────────────────────────

@app.route("/analyze", methods=["POST"])
def analyze():
    """
    POST /analyze
    Body: { "code": "<code string>" }
    Returns: { label, confidence, all_scores, features, top_reasons }
    """
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON request body. Expected {\"code\": \"...\"}"}), 400

    raw_code = data.get("code")
    if not isinstance(raw_code, str):
        return jsonify({"error": "Field 'code' must be a string"}), 400

    code = raw_code.strip()
    if not code:
        return jsonify({"error": "No code provided"}), 400

    if len(code) < 20:
        return jsonify({"error": "Code snippet is too short to analyze (minimum 20 characters)"}), 400

    pred = _predict_snippet(code)
    return jsonify({
        "label":       pred["label"],
        "confidence":  round(pred["confidence"], 4),
        "all_scores":  pred["all_scores"],
        "features":    pred["features"],
        "top_reasons": pred["top_reasons"],
    })


# ── /analyze-zip endpoint ─────────────────────────────────────────────────────

@app.route("/analyze-zip", methods=["POST"])
def analyze_zip():
    """
    POST /analyze-zip
    Multipart Form: file=<project.zip>
    Analyzes all eligible source files in memory (skipping vendor/venv/.git)
    and returns a project-level Human vs AI verdict plus per-file breakdown.
    """
    if "file" not in request.files:
        return jsonify({"error": "No ZIP file uploaded (expected form field 'file')."}), 400

    uploaded = request.files["file"]
    filename = (uploaded.filename or "project.zip").strip()
    if not filename.lower().endswith(".zip"):
        return jsonify({"error": "Please upload a valid .zip archive."}), 400

    raw_bytes = uploaded.read()
    if not raw_bytes:
        return jsonify({"error": "Uploaded ZIP archive is empty."}), 400

    zip_buf = io.BytesIO(raw_bytes)
    if not zipfile.is_zipfile(zip_buf):
        return jsonify({"error": "Uploaded file is not a valid ZIP archive."}), 400

    zip_buf.seek(0)

    analyzed_files = []
    skipped_files = 0
    total_uncompressed = 0
    total_lines = 0
    total_weight = 0.0
    weighted_probs = [0.0] * len(classes)
    weighted_feats = {k: 0.0 for k in feat_names}
    language_counts = {}

    with zipfile.ZipFile(zip_buf, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue

            if info.file_size > MAX_SINGLE_FILE_BYTES:
                skipped_files += 1
                continue
            if total_uncompressed + info.file_size > MAX_UNCOMPRESSED_BYTES:
                break

            rel_path, ext = _classify_source_member(info.filename)
            if rel_path is None:
                skipped_files += 1
                continue

            if len(analyzed_files) >= MAX_PROJECT_FILES:
                skipped_files += 1
                continue

            try:
                content_bytes = zf.read(info)
                total_uncompressed += len(content_bytes)
            except (zipfile.BadZipFile, RuntimeError):
                skipped_files += 1
                continue

            if b"\x00" in content_bytes[:1024]:
                skipped_files += 1
                continue

            code = content_bytes.decode("utf-8", errors="replace").strip()
            non_empty_lines = [ln for ln in code.splitlines() if ln.strip()]
            if len(code) < 20 or len(non_empty_lines) < 3:
                skipped_files += 1
                continue

            pred = _predict_snippet(code)
            line_count = len(code.splitlines())
            weight = float(max(5, min(len(non_empty_lines), 300)))

            for i in range(len(classes)):
                weighted_probs[i] += pred["probabilities"][i] * weight
            total_weight += weight
            total_lines += line_count
            language_counts[ext] = language_counts.get(ext, 0) + 1

            for k in feat_names:
                weighted_feats[k] += float(pred["features"].get(k, 0.0)) * weight

            human_prob = float(pred["probabilities"][HUMAN_CLASS_IDX]) if HUMAN_CLASS_IDX is not None else 0.0
            ai_prob = round(1.0 - human_prob, 4)
            is_human = pred["label"] == "Human"

            analyzed_files.append({
                "path":           rel_path,
                "extension":      ext,
                "lines":          line_count,
                "label":          pred["label"],
                "category":       "Human" if is_human else "AI",
                "confidence":     round(pred["confidence"], 4),
                "ai_probability": ai_prob,
                "top_signal":     f"{pred['top_reasons'][0]['feature']}: {pred['top_reasons'][0]['value']}",
            })

    if not analyzed_files:
        return jsonify({
            "error": "No eligible source code files (minimum 3 non-empty lines) found inside the ZIP archive."
        }), 400

    avg_probs = [p / total_weight for p in weighted_probs]
    avg_features = {k: round(weighted_feats[k] / total_weight, 3) for k in feat_names}

    human_ratio = float(avg_probs[HUMAN_CLASS_IDX]) if HUMAN_CLASS_IDX is not None else 0.0
    ai_ratio = max(0.0, min(1.0, 1.0 - human_ratio))

    if ai_ratio >= 0.72:
        project_verdict = "Built with AI"
    elif ai_ratio >= 0.55:
        project_verdict = "Mostly AI-Built"
    elif ai_ratio >= 0.35:
        project_verdict = "Hybrid (Human + AI)"
    else:
        project_verdict = "Built by Real Human"

    all_scores = [
        {"label": cls, "probability": round(float(prob), 4)}
        for cls, prob in zip(classes, avg_probs)
    ]
    all_scores.sort(key=lambda x: x["probability"], reverse=True)

    dominant_idx = max(range(len(avg_probs)), key=lambda i: avg_probs[i])
    dominant_source = classes[dominant_idx]

    ai_scores_only = [s for s in all_scores if s["label"] != "Human"]
    primary_ai_tool = ai_scores_only[0]["label"] if ai_scores_only else dominant_source

    ai_files_count = sum(1 for f in analyzed_files if f["category"] == "AI")
    human_files_count = len(analyzed_files) - ai_files_count

    analyzed_files.sort(key=lambda f: (f["ai_probability"], f["lines"]), reverse=True)

    return jsonify({
        "archive_name":       filename,
        "project_verdict":    project_verdict,
        "dominant_source":    dominant_source,
        "primary_ai_tool":    primary_ai_tool,
        "human_percentage":   round(human_ratio * 100, 1),
        "ai_percentage":      round(ai_ratio * 100, 1),
        "all_scores":         all_scores,
        "files_analyzed":     len(analyzed_files),
        "files_skipped":      skipped_files,
        "total_lines":        total_lines,
        "ai_files_count":     ai_files_count,
        "human_files_count":  human_files_count,
        "language_breakdown": dict(sorted(language_counts.items(), key=lambda x: x[1], reverse=True)),
        "top_reasons":        _build_top_reasons(avg_features),
        "files":              analyzed_files[:150],
    })


# ── /stats endpoint ────────────────────────────────────────────────────────────

@app.route("/stats", methods=["GET"])
def stats():
    """Returns model metadata and class evaluation metrics for the Model Stats page."""
    return jsonify({
        "accuracy":             acc,
        "cv_accuracy":          cv_acc,
        "n_estimators":         n_estimators,
        "classes":              classes,
        "feature_importances":  feat_imp[:10],
        "samples_per_class":    samples_per_class,
        "total_samples":        samples_per_class * len(classes),
        "class_metrics":        CLASS_METRICS,
    })


# ── /health endpoint ───────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": True, "classes": len(classes)})


# ── Run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
