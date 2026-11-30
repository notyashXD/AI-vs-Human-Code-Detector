"""
train_model.py
--------------
Generates synthetic code samples per class, extracts features,
trains a Random Forest classifier, and saves model.pkl.

Run once:  python train_model.py
"""

import random
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from feature_extractor import extract_features, features_to_vector

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC CODE SAMPLE GENERATORS
# Each generator produces a code snippet with the stylistic fingerprint of
# the corresponding class. The patterns are intentionally distinct so the
# Random Forest can learn clean decision boundaries.
# ─────────────────────────────────────────────────────────────────────────────

FUNC_NAMES_HUMAN  = ["calc", "proc", "run", "do_thing", "handleData", "myFunc", "tmp", "helper", "util", "fix"]
FUNC_NAMES_GPT    = ["calculate_total", "process_data", "validate_input", "fetch_results", "generate_report", "compute_average", "parse_response", "format_output"]
FUNC_NAMES_COPILOT= ["get_value", "set_item", "load_data", "save_file", "parse_line", "build_query", "read_config", "write_log"]
FUNC_NAMES_CLAUDE = ["calculate_statistical_mean", "validate_and_process_input", "fetch_paginated_results", "serialize_model_output", "transform_data_frame"]
FUNC_NAMES_GEMINI = ["analyze_data", "process_request", "compute_result", "generate_output", "handle_event", "update_state"]

VAR_SHORT = ["x", "y", "n", "i", "v", "d", "r", "tmp", "res", "val"]
VAR_LONG  = ["result", "data_frame", "processed_output", "final_result", "error_message", "response_data", "computed_value"]


def _indent(code, n=4):
    return "\n".join((" " * n) + line for line in code.splitlines())


# ── Human ────────────────────────────────────────────────────────────────────

def gen_human():
    fn  = random.choice(FUNC_NAMES_HUMAN)
    var = random.choice(VAR_SHORT)
    magic = random.randint(2, 99)
    snippets = [
        f"""def {fn}(data):
    {var} = []
    for i in range(len(data)):
        if data[i] > {magic}:
            {var}.append(data[i] * 2)
    return {var}

result = {fn}([10, 50, 200, 3, 87])
print(result)
""",
        f"""# quick script
def {fn}(x, y):
    r = x + y
    if r > {magic}:
        return r * 2
    else:
        return r

print({fn}({random.randint(1,50)}, {random.randint(1,50)}))
""",
        f"""import os

def {fn}(path):
    files = os.listdir(path)
    res = []
    for f in files:
        if f.endswith('.py'):
            res.append(f)
    return res

d = {fn}('.')
print(len(d))
""",
        f"""def {fn}(nums):
    total = 0
    for n in nums:
        total += n
    avg = total / len(nums)
    return avg

data = [{', '.join(str(random.randint(1,100)) for _ in range(6))}]
print({fn}(data))
""",
        f"""class {fn.capitalize()}:
    def __init__(self):
        self.data = []
        self.count = 0

    def add(self, item):
        self.data.append(item)
        self.count += 1

    def get(self):
        return self.data

obj = {fn.capitalize()}()
obj.add({random.randint(1, 99)})
print(obj.get())
"""
    ]
    return random.choice(snippets)


# ── ChatGPT ──────────────────────────────────────────────────────────────────

def gen_chatgpt():
    fn  = random.choice(FUNC_NAMES_GPT)
    var = random.choice(VAR_LONG)
    snippets = [
        f"""def {fn}(data: list) -> list:
    \"\"\"
    Process the input data and return a filtered, transformed list.

    Args:
        data (list): The input list of numeric values.

    Returns:
        list: A list of processed values meeting the criteria.
    \"\"\"
    # Initialize the result list to store processed values
    {var} = []

    # Iterate over each item in the input data
    for index, item in enumerate(data):
        # Apply transformation if the item meets the condition
        if item > 0:
            transformed_value = item * 2 + index
            {var}.append(transformed_value)

    return {var}


# Example usage
if __name__ == "__main__":
    sample_data = [1, -2, 3, 0, 5]
    output = {fn}(sample_data)
    print(f"Processed output: {{output}}")
""",
        f"""from typing import Optional, List

def {fn}(items: List[str], threshold: int = 10) -> Optional[str]:
    \"\"\"
    Validate and process a list of string items.

    Args:
        items (List[str]): List of string items to process.
        threshold (int): Maximum allowed length. Defaults to 10.

    Returns:
        Optional[str]: The first valid item, or None if none found.
    \"\"\"
    # Filter items based on length threshold
    valid_items = [item for item in items if len(item) <= threshold]

    # Return the first valid item if available
    if valid_items:
        return valid_items[0]

    # Return None if no valid items found
    return None


# Example usage demonstrating the function
if __name__ == "__main__":
    sample_items = ["hello", "world", "this_is_a_very_long_item", "ok"]
    result = {fn}(sample_items)
    print(f"Result: {{result}}")
""",
        f"""import json
from typing import Dict, Any

def {fn}(payload: Dict[str, Any]) -> Dict[str, Any]:
    \"\"\"
    Parse and validate the incoming JSON payload.

    Args:
        payload (Dict[str, Any]): The raw request payload.

    Returns:
        Dict[str, Any]: A cleaned and validated response dictionary.

    Raises:
        ValueError: If required fields are missing from the payload.
    \"\"\"
    # Validate required fields
    required_fields = ["id", "name", "value"]
    for field in required_fields:
        if field not in payload:
            raise ValueError(f"Missing required field: {{field}}")

    # Extract and transform the data
    processed_data = {{
        "id": int(payload["id"]),
        "name": str(payload["name"]).strip(),
        "value": float(payload["value"]),
        "is_valid": True
    }}

    return processed_data
"""
    ]
    return random.choice(snippets)


# ── GitHub Copilot ───────────────────────────────────────────────────────────

def gen_copilot():
    fn  = random.choice(FUNC_NAMES_COPILOT)
    snippets = [
        f"""def {fn}(path: str) -> list:
    # Read lines from file
    with open(path, 'r') as f:
        lines = f.readlines()
    return [line.strip() for line in lines if line.strip()]


def write_result(path: str, data: list) -> None:
    # Write data to file
    with open(path, 'w') as f:
        for item in data:
            f.write(str(item) + '\\n')
""",
        f"""def {fn}(url: str, timeout: int = 30) -> dict:
    # Fetch data from URL
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return {{"status": response.status, "data": response.read().decode()}}
    except Exception as e:
        return {{"status": -1, "error": str(e)}}
""",
        f"""def {fn}(items: list, key: str) -> dict:
    # Group items by key
    groups = {{}}
    for item in items:
        k = item.get(key, 'unknown')
        if k not in groups:
            groups[k] = []
        groups[k].append(item)
    return groups


def flatten(nested: list) -> list:
    # Flatten nested list
    return [item for sublist in nested for item in sublist]
""",
        f"""import os
import json

def {fn}(directory: str) -> list:
    # Load all JSON files from directory
    results = []
    for filename in os.listdir(directory):
        if filename.endswith('.json'):
            filepath = os.path.join(directory, filename)
            with open(filepath) as f:
                results.append(json.load(f))
    return results


def {fn}_single(filepath: str) -> dict:
    # Load single config file
    with open(filepath) as f:
        return json.load(f)
"""
    ]
    return random.choice(snippets)


# ── Claude ────────────────────────────────────────────────────────────────────

def gen_claude():
    fn  = random.choice(FUNC_NAMES_CLAUDE)
    snippets = [
        f"""from typing import Optional, Union, List, Dict, Any
from dataclasses import dataclass


@dataclass
class ProcessingResult:
    \"\"\"Represents the outcome of a data processing operation.\"\"\"
    success: bool
    data: Optional[Any]
    error_message: Optional[str] = None


def {fn}(
    raw_data: List[Dict[str, Any]],
    *,
    strict_mode: bool = False,
    max_items: int = 1000,
) -> ProcessingResult:
    \"\"\"
    Validate and process a collection of data records.

    This function applies a series of validation checks and transformations
    to ensure data integrity before downstream processing.

    Args:
        raw_data: A list of dictionaries representing data records.
        strict_mode: When True, any validation failure raises immediately.
        max_items: Maximum number of records to process in a single call.

    Returns:
        A ProcessingResult containing the processed data or error details.

    Raises:
        ValueError: If strict_mode is True and a validation error occurs.
    \"\"\"
    if not raw_data:
        return ProcessingResult(success=False, data=None, error_message="Input data is empty")

    if len(raw_data) > max_items:
        return ProcessingResult(
            success=False,
            data=None,
            error_message=f"Input exceeds maximum size of {{max_items}} items"
        )

    processed_records: List[Dict[str, Any]] = []

    for index, record in enumerate(raw_data):
        try:
            # Validate required structure
            if not isinstance(record, dict):
                raise ValueError(f"Record at index {{index}} must be a dictionary")

            # Apply transformation
            processed_record = {{
                key: str(value).strip() if isinstance(value, str) else value
                for key, value in record.items()
            }}
            processed_records.append(processed_record)

        except ValueError as error:
            if strict_mode:
                raise
            return ProcessingResult(success=False, data=None, error_message=str(error))

    return ProcessingResult(success=True, data=processed_records)
""",
        f"""from typing import Generator, Iterator, TypeVar

T = TypeVar('T')


def {fn}(
    sequence: list,
    chunk_size: int,
    *,
    include_remainder: bool = True,
) -> Generator[list, None, None]:
    \"\"\"
    Split a sequence into fixed-size chunks, yielding each as a generator.

    Args:
        sequence: The input sequence to partition.
        chunk_size: The maximum size of each chunk.
        include_remainder: Whether to yield the final partial chunk.

    Yields:
        Successive chunks of the input sequence.

    Example:
        >>> list({fn}([1, 2, 3, 4, 5], chunk_size=2))
        [[1, 2], [3, 4], [5]]
    \"\"\"
    assert chunk_size > 0, "chunk_size must be a positive integer"

    total_items = len(sequence)
    for start_index in range(0, total_items, chunk_size):
        chunk = sequence[start_index : start_index + chunk_size]
        if len(chunk) == chunk_size or include_remainder:
            yield chunk
"""
    ]
    return random.choice(snippets)


# ── Gemini ────────────────────────────────────────────────────────────────────

def gen_gemini():
    fn  = random.choice(FUNC_NAMES_GEMINI)
    snippets = [
        f"""def {fn}(data):
    \"\"\"Analyzes the provided data and returns a summary.\"\"\"
    if not data:
        return {{"status": "error", "message": "No data provided"}}

    total = sum(data)
    average = total / len(data)
    max_val = max(data)
    min_val = min(data)

    return {{
        "status": "success",
        "total": total,
        "average": average,
        "max": max_val,
        "min": min_val,
        "count": len(data)
    }}

# Example
data_points = [{', '.join(str(random.randint(1, 100)) for _ in range(5))}]
summary = {fn}(data_points)
print(summary)
""",
        f"""import re

def {fn}(text: str) -> dict:
    \"\"\"Process the input text and extract structured information.\"\"\"
    words = text.lower().split()
    word_count = len(words)
    sentences = re.split(r'[.!?]+', text)
    sentence_count = len([s for s in sentences if s.strip()])

    word_freq = {{}}
    for word in words:
        word_freq[word] = word_freq.get(word, 0) + 1

    return {{
        "word_count": word_count,
        "sentence_count": sentence_count,
        "unique_words": len(word_freq),
        "top_words": sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:5]
    }}
""",
        f"""def {fn}(items: list, config: dict = None) -> list:
    \"\"\"
    Process a list of items based on the provided configuration.

    Args:
      items: The list of items to process.
      config: Optional configuration dictionary.

    Returns:
      A list of processed items.
    \"\"\"
    if config is None:
        config = {{}}

    filter_fn = config.get('filter', lambda x: x)
    transform_fn = config.get('transform', lambda x: x)

    processed = []
    for item in items:
        if filter_fn(item):
            processed.append(transform_fn(item))

    return processed
"""
    ]
    return random.choice(snippets)


# ─────────────────────────────────────────────────────────────────────────────
# BUILD DATASET
# ─────────────────────────────────────────────────────────────────────────────

GENERATORS = {
    "Human":         gen_human,
    "ChatGPT":       gen_chatgpt,
    "GitHub Copilot":gen_copilot,
    "Claude":        gen_claude,
    "Gemini":        gen_gemini,
}

SAMPLES_PER_CLASS = 200  # 200 × 5 = 1000 total samples

def build_dataset():
    X, y = [], []
    for label, generator in GENERATORS.items():
        print(f"  Generating {SAMPLES_PER_CLASS} samples for: {label}")
        for _ in range(SAMPLES_PER_CLASS):
            code = generator()
            features = extract_features(code)
            X.append(features_to_vector(features))
            y.append(label)
    return np.array(X), np.array(y)


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN + SAVE
# ─────────────────────────────────────────────────────────────────────────────

def train_and_save():
    print("=" * 50)
    print("  AI vs Human Code Detector — Model Training")
    print("=" * 50)

    print("\n[1/4] Building dataset...")
    X, y = build_dataset()
    print(f"  Total samples: {len(X)} | Features per sample: {X.shape[1]}")

    print("\n[2/4] Splitting into train/test sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n[3/4] Training Random Forest classifier...")
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    print("\n[4/4] Evaluating model...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Overall Accuracy: {acc * 100:.1f}%\n")
    print(classification_report(y_test, y_pred))

    # Save model + metadata
    feature_names = [
        "avg_line_length", "comment_ratio", "inline_comment_ratio",
        "has_docstring", "docstring_count", "has_type_hints", "type_hint_count",
        "blank_line_ratio", "try_except_ratio", "function_count",
        "avg_var_name_length", "magic_number_count", "max_nesting_depth",
        "assert_count", "comprehension_count", "lambda_count",
        "snake_case_ratio", "camel_case_ratio", "return_annotations",
        "print_ratio", "fstring_count", "code_length_log",
    ]
    importances = model.feature_importances_.tolist()
    top_features = sorted(
        zip(feature_names, importances), key=lambda x: x[1], reverse=True
    )

    payload = {
        "model": model,
        "classes": list(GENERATORS.keys()),
        "feature_names": feature_names,
        "feature_importances": [{"name": n, "importance": round(i, 4)} for n, i in top_features],
        "accuracy": round(acc, 4),
        "samples_per_class": SAMPLES_PER_CLASS,
    }

    joblib.dump(payload, "model.pkl")
    print("\n  ✓ Model saved to model.pkl")
    print("=" * 50)


if __name__ == "__main__":
    train_and_save()
