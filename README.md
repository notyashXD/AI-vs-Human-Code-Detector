# CodeSense — AI vs Human Code Detector

An intelligent, explainable machine-learning system designed to detect and attribute Python source code authorship across five distinct categories:
- **Human Developer**
- **OpenAI ChatGPT**
- **Anthropic Claude**
- **Google Gemini**
- **GitHub Copilot**

The platform extracts 22 structural, lexical, and syntactic stylometric features using Python's Abstract Syntax Tree (`ast`) and classifies code through an optimized Random Forest ensemble, providing sub-50ms CPU inference, confidence distributions, and explainable feature contributions.

---

## Architecture & System Workflow

```
[ User Python Snippet / File Upload ]
                 │
                 ▼
[ Frontend Web Application (HTML5 / Modern Dark UI) ]
                 │ (HTTP POST /analyze)
                 ▼
[ Flask REST API Controller ]
                 │
                 ▼
[ AST & Lexical Feature Extraction Engine ]
   ├── Lexical: Line ratios, comment density, naming styles
   ├── Syntactic: AST node frequencies, functions, classes
   └── Structural: Nesting depth, cyclomatic complexity, entropy
                 │
                 ▼ (22-Dimensional Feature Vector)
[ Random Forest Multi-Class Ensemble Classifier ]
                 │
                 ▼
[ Calibrated Posterior Probabilities & Top Feature Drivers ]
                 │
                 ▼
[ Interactive Verdict Banner, Confidence Bars & Visual Insights ]
```

---

## Key Features

- **Multi-Class Attribution**: Differentiates between human coding styles and specific generative AI tools.
- **Explainable AI (XAI)**: Identifies the top stylometric features driving each specific prediction.
- **Stateless & Lightweight**: Operates on standard CPU environments with negligible memory footprint and sub-50ms latency.
- **Full-Stack Application**: Includes both an interactive web dashboard and a REST API for automated integrations.

---

## Project Structure

```
├── assets/                  # Architecture and UI preview graphics
├── backend/                 # Python backend service
│   ├── app.py               # Flask REST API endpoints (/analyze, /stats, /health)
│   ├── feature_extractor.py # 22-dimensional AST & stylometric extractor
│   ├── train_model.py       # Model training routine
│   ├── train_model_final.py # Calibrated multi-class training pipeline
│   ├── requirements.txt     # Python runtime dependencies
│   └── model.pkl            # Pre-trained Random Forest model
├── frontend/                # Interactive client application
│   ├── index.html           # Project landing and feature overview
│   ├── detector.html        # Real-time code analysis workspace
│   ├── how-it-works.html    # Stylometry methodology documentation
│   ├── model-stats.html     # Evaluation metrics and performance charts
│   ├── about.html           # Project background and author info
│   ├── app.js               # Frontend controller and API integration
│   ├── style.css            # Stylesheet and layout definitions
│   └── favicon.svg          # Branding icons
├── scripts/                 # Utility evaluation scripts
│   ├── generate_all_diagrams.py
│   └── generate_eval_charts.py
└── .gitignore               # Ignored build artifacts, PDFs, and environments
```

---

## 22 Stylometric Feature Reference

The feature extraction pipeline analyzes three fundamental dimensions of code structure:

| # | Feature Key | Dimension | Description |
|---|---|---|---|
| 1 | `total_lines` | Lexical | Total line count of the source code |
| 2 | `blank_line_ratio` | Lexical | Ratio of whitespace lines to total lines |
| 3 | `comment_ratio` | Lexical | Frequency of comment lines relative to code |
| 4 | `inline_comment_ratio` | Lexical | Frequency of trailing comments on statement lines |
| 5 | `has_docstring` | Lexical | Indicator for module/class/function docstrings |
| 6 | `docstring_count` | Lexical | Total number of docstring blocks |
| 7 | `function_count` | Syntactic | Count of `FunctionDef` nodes in AST |
| 8 | `avg_line_length` | Lexical | Mean character length across non-empty lines |
| 9 | `max_nesting_depth` | Structural | Maximum indentation and control block nesting depth |
| 10 | `avg_var_name_length` | Lexical | Mean character length of extracted variable identifiers |
| 11 | `snake_case_ratio` | Lexical | Proportion of identifiers matching `snake_case` |
| 12 | `camel_case_ratio` | Lexical | Proportion of identifiers matching `CamelCase` |
| 13 | `has_type_hints` | Syntactic | Binary flag indicating static typing annotations |
| 14 | `type_hint_count` | Syntactic | Total count of parameter type annotations |
| 15 | `return_annotations` | Syntactic | Proportion of functions with explicit return type hints |
| 16 | `try_except_ratio` | Syntactic | Frequency of defensive error-handling blocks |
| 17 | `comprehension_count`| Syntactic | Number of list, dict, and set comprehensions |
| 18 | `lambda_count` | Syntactic | Number of anonymous lambda functions |
| 19 | `assert_count` | Syntactic | Usage of runtime assertions |
| 20 | `magic_number_count` | Structural | Presence of unnamed numerical literals outside common constants |
| 21 | `print_ratio` | Syntactic | Frequency of debug print calls |
| 22 | `code_length_log` | Structural | Logarithmic scale of total program length |

---

## Getting Started

### Prerequisites

- **Python 3.9+** (Tested on Python 3.9, 3.10, 3.11, 3.12, 3.13, 3.14)
- Web browser (Chrome, Firefox, Safari, Edge)

### 1. Backend Setup

```bash
# Navigate to the backend directory
cd backend

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt

# Run the Flask backend service (runs on port 5001)
python app.py
```

The API service will start at `http://127.0.0.1:5001`.

### 2. Frontend Setup

In a separate terminal:

```bash
# Navigate to the frontend directory
cd frontend

# Serve static files locally
python3 -m http.server 3000
```

Open `http://localhost:3000` in your browser.

---

## REST API Reference

### 1. Analyze Code Snippet

- **Endpoint**: `POST /analyze`
- **Content-Type**: `application/json`

**Request Body:**
```json
{
  "code": "def fibonacci(n: int) -> list[int]:\n    \"\"\"Return first n numbers.\"\"\"\n    sequence = [0, 1]\n    while len(sequence) < n:\n        sequence.append(sequence[-1] + sequence[-2])\n    return sequence[:n]"
}
```

**Response (200 OK):**
```json
{
  "prediction": "ChatGPT",
  "confidence": 94.2,
  "probabilities": {
    "ChatGPT": 94.2,
    "Claude": 2.8,
    "Gemini": 1.5,
    "GitHub Copilot": 0.9,
    "Human": 0.6
  },
  "top_features": [
    {"feature": "docstring_count", "value": 1, "importance": "High"},
    {"feature": "return_annotations", "value": 1, "importance": "High"},
    {"feature": "has_type_hints", "value": 1, "importance": "Moderate"}
  ]
}
```

### 2. Model Health & Status

- **Endpoint**: `GET /health`
- **Response (200 OK):**
```json
{
  "status": "ok"
}
```

### 3. Model Information

- **Endpoint**: `GET /stats`
- **Response (200 OK):**
```json
{
  "accuracy": 98.8,
  "classes": ["ChatGPT", "Claude", "Gemini", "GitHub Copilot", "Human"]
}
```

---

## Author & Credits

Developed by **Yash Mishra** ([@notyashXD](https://github.com/notyashXD))  
Department of Computer Science & Engineering, Faculty of Engineering  
Medi-Caps University, Indore
