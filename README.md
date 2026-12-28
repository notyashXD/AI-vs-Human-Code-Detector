# CodeSense — AI vs Human Code Detector

An intelligent, explainable machine-learning system designed to detect and attribute source code authorship across five distinct categories:
- **Human Developer**
- **OpenAI ChatGPT**
- **Anthropic Claude**
- **Google Gemini**
- **GitHub Copilot**

CodeSense extracts **22 structural, lexical, and syntactic stylometric features** (`backend/feature_extractor.py`) and classifies code through a **300-tree Random Forest ensemble calibrated with 5-fold isotonic calibration**, achieving **98.8% test accuracy** (`98.4%` 5-fold CV) with sub-50ms CPU inference. Users can analyze individual code snippets **or upload an entire project as a `.zip` archive** to evaluate whether a codebase was built with AI or by a real human developer.

---

## Architecture & System Workflow

```
[ Code Snippet OR Whole Project (.zip) ]
                 │
                 ▼
[ Web Dashboard (5-Page HTML5 / CSS3 / ES6 + Chart.js) ]
                 │ (POST /analyze  or  POST /analyze-zip)
                 ▼
[ Flask REST Controller & Static Server (:5001) ]
                 │
                 ▼
[ Pure-Python Stylometric Extractor (22 Metrics) ]
   ├── Lexical: Line lengths, comments, inline notes, spacing, casing
   ├── Documentation & Typing: Docstrings, type hints, return tags, f-strings
   └── Structural: Functions, nesting depth, try/except, asserts, magic numbers
                 │
                 ▼ (22-D Feature Vector / Multi-File Aggregator)
[ Calibrated 300-Tree Random Forest Classifier (model.pkl) ]
                 │
                 ▼
[ Human vs AI Verdict, File Breakdown, Probabilities & Top-5 Drivers ]
```

---

## Key Features

- **Snippet & Whole-Project `.zip` Detection**: Analyze a pasted snippet or scan an entire zipped codebase in memory (automatically skipping `node_modules/`, `venv/`, `.git/`, `__pycache__/`, and binary files).
- **Human vs AI Breakdown**: Outputs both binary project attribution (`Built by Real Human`, `Hybrid (Human + AI)`, `Built with AI`) and per-file class predictions.
- **Multi-Class AI Attribution**: Separates human coding habits from ChatGPT, Claude, Gemini, and GitHub Copilot.
- **Explainable AI (XAI)**: Displays the top 5 stylometric features driving every prediction alongside measured snippet/project metrics.
- **Zero Heavy Dependencies & Fast CPU Runtime**: Runs cleanly on CPU in `<50ms` per snippet with zero persistent file storage.

---

## Project Structure

```
├── api/                      # Vercel WSGI entrypoint (index.py)
├── assets/                   # Architecture and UI preview graphics
├── backend/                  # Python Flask backend & ML model
│   ├── app.py                # Serves frontend on / + /analyze, /analyze-zip, /stats, /health
│   ├── feature_extractor.py  # 22-dimensional regex & indentation feature extractor
│   ├── portable_predictor.py # Zero-dependency inference runtime (<10 MB serverless bundle)
│   ├── model_portable.json.gz# Compressed calibrated model artifact (2.6 MB)
│   ├── train_model.py        # Initial baseline training script
│   ├── train_model_final.py  # Calibrated 300-tree Random Forest training pipeline
│   ├── requirements.txt      # Training/local dependencies
│   └── model.pkl             # Pre-trained calibrated sklearn model artifact
├── vercel.json               # Vercel serverless routing & bundle config
├── .vercelignore             # Excludes venv/assets/docs from Vercel bundles
├── requirements.txt          # Minimal runtime dependencies for Vercel (Flask + CORS)
├── frontend/                # 5-page warm editorial client web app
│   ├── index.html           # Landing overview & 3-step summary
│   ├── detector.html        # Live Snippet + Whole Project ZIP Analyzer
│   ├── how-it-works.html    # Plain-English demo walkthrough & visual examples
│   ├── model-stats.html     # Live accuracy, tree count & Chart.js insights
│   ├── about.html           # Project timeline & methodology FAQ
│   ├── app.js               # Snippet & ZIP API integration controller
│   ├── style.css            # Warm editorial styling & responsive layouts
│   └── favicon.svg / logo.svg
├── scripts/                 # Diagram & evaluation chart utilities
│   ├── generate_all_diagrams.py
│   └── generate_eval_charts.py
└── .gitignore               # Excluded local build artifacts, docs & environments
```

---

## 22 Stylometric Features Reference

| # | Feature Key | Dimension | Description |
|---|---|---|---|
| 1 | `avg_line_length` | Lexical | Mean character length across non-empty lines |
| 2 | `comment_ratio` | Lexical | Proportion of comment/docstring lines to total lines |
| 3 | `inline_comment_ratio` | Lexical | Trailing comments alongside executable code statements |
| 4 | `has_docstring` | Documentation | Binary flag for triple-quoted docstrings or section banners |
| 5 | `docstring_count` | Documentation | Count of docstring, multi-line comment, or header blocks |
| 6 | `has_type_hints` | Typing | Presence of parameter/variable type annotations |
| 7 | `type_hint_count` | Typing | Total explicit type annotation count |
| 8 | `blank_line_ratio` | Lexical | Ratio of blank formatting lines to total lines |
| 9 | `try_except_ratio` | Structural | Frequency of defensive `try/except`/`catch` error handling |
| 10 | `function_count` | Structural | Declared functions (`def`, `function`, arrow functions, etc.) |
| 11 | `avg_var_name_length` | Lexical | Mean identifier length in variable assignments |
| 12 | `magic_number_count` | Structural | Numeric literals left inline outside `0`/`1` constants |
| 13 | `max_nesting_depth` | Structural | Maximum 4-space indentation control depth |
| 14 | `assert_count` | Structural | Invariant `assert` / `stopifnot` checks |
| 15 | `comprehension_count` | Syntactic | List/dict comprehensions or functional `map` calls |
| 16 | `lambda_count` | Syntactic | Anonymous `lambda` / arrow expressions |
| 17 | `snake_case_ratio` | Lexical | Fraction of identifiers using `snake_case` |
| 18 | `camel_case_ratio` | Lexical | Fraction of identifiers using `camelCase` |
| 19 | `return_annotations` | Typing | Explicit function return annotations (`-> Type`) |
| 20 | `print_ratio` | Structural | Debug print (`print`, `console.log`, etc.) frequency |
| 21 | `fstring_count` | Syntactic | Python f-string / JS template literal interpolations |
| 22 | `code_length_log` | Structural | Natural log length scale (`log1p(len(code))`) |

---

## Getting Started

### Prerequisites

- **Python 3.9+**
- Web browser (Chrome, Firefox, Safari, Edge)

### Run the Full Application (Single Server)

```bash
cd backend
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5001/** in your browser (Flask serves both the 5-page frontend UI and all ML API endpoints on port `5001`).

---

## REST API Reference

### 1. Analyze Code Snippet — `POST /analyze`
- **Body**: `{ "code": "<source string>" }`
- **Response (`200 OK`)**: `{ "label", "confidence", "all_scores", "features", "top_reasons" }`

### 2. Analyze Whole Project ZIP — `POST /analyze-zip`
- **Body (`multipart/form-data`)**: `file=<project.zip>` (up to 25 MB; non-code/vendor directories ignored in RAM)
- **Response (`200 OK`)**:
  - `project_verdict`: `"Built by Real Human"` / `"Hybrid (Human + AI)"` / `"Mostly AI-Built"` / `"Built with AI"`
  - `human_percentage`, `ai_percentage`, `dominant_source`, `primary_ai_tool`
  - `files_analyzed`, `files_skipped`, `total_lines`, `ai_files_count`, `human_files_count`, `language_breakdown`
  - `all_scores`, `top_reasons`, and per-file `files` array (`path`, `lines`, `category`, `label`, `confidence`, `top_signal`)

### 3. Model Metadata & Health
- `GET /stats`: Returns overall `accuracy`, `cv_accuracy`, `n_estimators`, `classes`, `samples_per_class`, `class_metrics`, and top 10 `feature_importances`.
- `GET /health`: Returns `{"status": "ok", "model_loaded": true, "classes": 5}`.

---

## Author & Credits

Developed by **Yash Mishra** ([@notyashXD](https://github.com/notyashXD))  
Department of Computer Science & Engineering  
Medi-Caps University, Indore
