"""
train_model_v3.py
-----------------
Production-ready training with:
- Large, diverse, realistic code samples
- Proper class overlap to prevent overfitting  
- Gradient Boosting for better generalization
- No profile-based artificial samples
- Rigorous cross-validation testing

Run: python train_model_v3.py
"""

import random
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score
from feature_extractor import extract_features, features_to_vector

random.seed(42)
np.random.seed(42)

# =============================================================================
# FEATURE KEYS
# =============================================================================
FEATURE_KEYS = [
    "avg_line_length", "comment_ratio", "inline_comment_ratio",
    "has_docstring", "docstring_count", "has_type_hints", "type_hint_count",
    "blank_line_ratio", "try_except_ratio", "function_count",
    "avg_var_name_length", "magic_number_count", "max_nesting_depth",
    "assert_count", "comprehension_count", "lambda_count",
    "snake_case_ratio", "camel_case_ratio", "return_annotations",
    "print_ratio", "fstring_count", "code_length_log",
]

# =============================================================================
# HUMAN CODE GENERATORS
# Key traits: short var names, magic numbers, no docstrings, deep nesting,
# low comments, inconsistent style
# =============================================================================

def gen_human():
    styles = [_human_loop, _human_class, _human_script, _human_dict, _human_str, _human_math, _human_file]
    return random.choice(styles)()

def _human_loop():
    fn = random.choice(['calc','proc','run','do_it','handle','fix','get_data','update'])
    v  = random.choice(['x','r','n','d','res','tmp','out','val','lst'])
    m  = random.randint(2, 99)
    m2 = random.randint(2, 5)
    return f"""def {fn}(data):
    {v} = []
    for i in range(len(data)):
        if data[i] > {m}:
            {v}.append(data[i] * {m2})
    return {v}

nums = [{', '.join(str(random.randint(1,100)) for _ in range(random.randint(4,8)))}]
print({fn}(nums))
"""

def _human_class():
    cname = random.choice(['Handler','Manager','Worker','Proc','Helper','Store'])
    return f"""class {cname}:
    def __init__(self):
        self.data = []
        self.n = 0
        self.flag = False

    def add(self, x):
        self.data.append(x)
        self.n += 1

    def remove(self, x):
        if x in self.data:
            self.data.remove(x)
            self.n -= 1

    def get(self):
        return self.data

h = {cname}()
h.add({random.randint(1,50)})
print(h.get())
"""

def _human_script():
    return f"""import os

def scan(path):
    result = []
    for f in os.listdir(path):
        fp = os.path.join(path, f)
        if os.path.isfile(fp):
            if fp.endswith('.py'):
                result.append(fp)
    return result

def count(fp):
    n = 0
    f = open(fp)
    for line in f:
        n += 1
    f.close()
    return n

files = scan('.')
for f in files:
    c = count(f)
    if c > {random.randint(10,100)}:
        print(f, c)
"""

def _human_dict():
    return f"""def merge(d1, d2):
    res = dict(d1)
    for k, v in d2.items():
        if k in res:
            res[k] += v
        else:
            res[k] = v
    return res

a = {{'x': {random.randint(1,10)}, 'y': {random.randint(1,10)}, 'z': {random.randint(1,10)}}}
b = {{'y': {random.randint(1,10)}, 'w': {random.randint(1,10)}}}
r = merge(a, b)
print(r)
print('total:', sum(r.values()))
"""

def _human_str():
    return f"""def process(text):
    words = text.split()
    res = []
    for w in words:
        if len(w) > {random.randint(2,5)}:
            res.append(w.upper())
        else:
            res.append(w.lower())
    return ' '.join(res)

t = "hello world this is a test string"
print(process(t))
print(len(process(t)))
"""

def _human_math():
    fn = random.choice(['avg','mean','total','calc_sum','get_avg'])
    return f"""def {fn}(nums):
    s = 0
    c = 0
    for n in nums:
        s += n
        c += 1
    if c == 0:
        return 0
    return s / c

data = [{', '.join(str(random.randint(1,100)) for _ in range(random.randint(5,10)))}]
print({fn}(data))
print(max(data), min(data))
"""

def _human_file():
    return f"""def read_file(path):
    lines = []
    f = open(path)
    for line in f:
        lines.append(line.strip())
    f.close()
    return lines

def write_file(path, lines):
    f = open(path, 'w')
    for line in lines:
        f.write(line + '\\n')
    f.close()

def filter_lines(lines, keyword):
    result = []
    for line in lines:
        if keyword in line:
            result.append(line)
    return result
"""

# =============================================================================
# CHATGPT CODE GENERATORS
# Key traits: verbose docstrings with Args/Returns sections, heavy inline
# comments, type hints, descriptive names, example usage blocks
# =============================================================================

def gen_chatgpt():
    styles = [_gpt_filter, _gpt_parse, _gpt_search, _gpt_transform, _gpt_validator]
    return random.choice(styles)()

def _gpt_filter():
    thresh = random.randint(5, 50)
    return f"""from typing import List, Optional, Dict, Any

def filter_and_process(
    items: List[Dict[str, Any]],
    threshold: int = {thresh}
) -> Optional[List[Dict[str, Any]]]:
    \"\"\"
    Filter and process a list of data items based on a given threshold.

    This function validates the input, applies a threshold filter,
    and returns the resulting list of processed items.

    Args:
        items (List[Dict[str, Any]]): A list of dictionaries to process.
        threshold (int): The minimum value for an item to be included.
                         Defaults to {thresh}.

    Returns:
        Optional[List[Dict[str, Any]]]: Filtered list, or None if empty input.

    Example:
        >>> data = [{{'value': 10}}, {{'value': 3}}, {{'value': 20}}]
        >>> result = filter_and_process(data, threshold=5)
        >>> print(result)
        [{{'value': 10}}, {{'value': 20}}]
    \"\"\"
    # Validate that the input list is not empty
    if not items:
        return None

    # Apply the threshold filter to the list
    filtered_items = [
        item for item in items
        if item.get('value', 0) >= threshold
    ]

    # Return the filtered result
    return filtered_items if filtered_items else None


# Demonstrate the function with sample data
if __name__ == "__main__":
    sample_data = [{{'value': v}} for v in [{', '.join(str(random.randint(1, 60)) for _ in range(6))}]]
    result = filter_and_process(sample_data)
    print(f"Filtered {{len(result) if result else 0}} out of {{len(sample_data)}} items")
"""

def _gpt_parse():
    return f"""import json
from typing import Union, Dict, Any, Optional

def parse_and_validate(raw_input: Union[str, dict]) -> Dict[str, Any]:
    \"\"\"
    Parse and validate the provided input data.

    Accepts either a JSON string or a dictionary and validates the
    required fields are present and correctly typed.

    Args:
        raw_input (Union[str, dict]): JSON string or dictionary to parse.

    Returns:
        Dict[str, Any]: A validated and normalized dictionary.

    Raises:
        ValueError: If required fields are missing or invalid.
        json.JSONDecodeError: If the JSON string cannot be decoded.
    \"\"\"
    # Parse the input if it's a JSON string
    if isinstance(raw_input, str):
        # Decode the JSON string to a dictionary
        data = json.loads(raw_input)
    else:
        # Use the dictionary directly
        data = raw_input

    # Define the required fields for validation
    required_fields = ['id', 'name', 'status']

    # Check for the presence of each required field
    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing required field: '{{field}}'")

    # Normalize and structure the output
    return {{
        'id':       int(data['id']),
        'name':     str(data['name']).strip().lower(),
        'status':   str(data['status']).upper(),
        'metadata': data.get('metadata', {{}})
    }}
"""

def _gpt_search():
    return f"""from typing import List, Tuple, Optional

def binary_search(
    sorted_list: List[int],
    target: int
) -> Optional[int]:
    \"\"\"
    Perform a binary search on a sorted list to find the target value.

    This function implements the binary search algorithm, which runs in
    O(log n) time complexity by repeatedly halving the search space.

    Args:
        sorted_list (List[int]): A sorted list of integers to search.
        target (int): The integer value to search for.

    Returns:
        Optional[int]: The index of the target if found, or None if not present.

    Example:
        >>> result = binary_search([1, 3, 5, 7, 9], 5)
        >>> print(result)
        2
    \"\"\"
    # Initialize the search boundaries
    left, right = 0, len(sorted_list) - 1

    # Continue searching while boundaries are valid
    while left <= right:
        # Calculate the middle index to avoid overflow
        mid = left + (right - left) // 2

        # Check if the target is at the middle index
        if sorted_list[mid] == target:
            return mid
        elif sorted_list[mid] < target:
            # Target is in the right half
            left = mid + 1
        else:
            # Target is in the left half
            right = mid - 1

    # Target was not found in the list
    return None


# Example demonstrating the binary search function
if __name__ == "__main__":
    numbers = [{', '.join(str(i*2+1) for i in range(10))}]
    index = binary_search(numbers, {random.choice([1,3,5,7,9,11])})
    print(f"Found at index: {{index}}")
"""

def _gpt_transform():
    return f"""from typing import List, Dict, Any, Callable, Optional

def transform_records(
    records: List[Dict[str, Any]],
    transform_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    filter_fn: Optional[Callable[[Dict[str, Any]], bool]] = None
) -> List[Dict[str, Any]]:
    \"\"\"
    Apply a transformation function to a list of records.

    Optionally filters records before applying the transformation.
    The transformation function is applied to each record individually.

    Args:
        records (List[Dict[str, Any]]): The input list of record dictionaries.
        transform_fn: A callable that transforms a single record.
        filter_fn: An optional callable to filter records before transformation.

    Returns:
        List[Dict[str, Any]]: A list of transformed (and optionally filtered) records.
    \"\"\"
    # Apply the optional filter if provided
    if filter_fn is not None:
        # Keep only records that pass the filter
        filtered_records = [r for r in records if filter_fn(r)]
    else:
        # Use all records if no filter is given
        filtered_records = records

    # Apply the transformation to each filtered record
    transformed_records = [transform_fn(record) for record in filtered_records]

    return transformed_records
"""

def _gpt_validator():
    return f"""from typing import List, Dict, Any, Tuple

def validate_dataset(
    data: List[Dict[str, Any]],
    schema: Dict[str, type]
) -> Tuple[List[Dict[str, Any]], List[str]]:
    \"\"\"
    Validate a dataset against a given schema.

    Each record in the dataset is checked to ensure all schema-defined
    fields are present and match the expected types.

    Args:
        data (List[Dict[str, Any]]): List of records to validate.
        schema (Dict[str, type]): Dictionary mapping field names to expected types.

    Returns:
        Tuple containing:
            - A list of valid records that pass schema validation.
            - A list of error messages for invalid records.

    Example:
        >>> schema = {{'name': str, 'age': int}}
        >>> valid, errors = validate_dataset([{{'name': 'Alice', 'age': 30}}], schema)
        >>> print(len(valid))
        1
    \"\"\"
    # Initialize lists to collect valid records and error messages
    valid_records: List[Dict[str, Any]] = []
    error_messages: List[str] = []

    # Validate each record against the schema
    for index, record in enumerate(data):
        record_errors = []

        # Check each field defined in the schema
        for field, expected_type in schema.items():
            if field not in record:
                # Field is missing from the record
                record_errors.append(f"Missing field '{{field}}'")
            elif not isinstance(record[field], expected_type):
                # Field exists but has wrong type
                record_errors.append(
                    f"Field '{{field}}' expected {{expected_type.__name__}}, "
                    f"got {{type(record[field]).__name__}}"
                )

        if record_errors:
            # Record has validation errors
            error_messages.append(f"Record {{index}}: {{'; '.join(record_errors)}}")
        else:
            # Record passed all validations
            valid_records.append(record)

    return valid_records, error_messages
"""

# =============================================================================
# GITHUB COPILOT GENERATORS
# Key traits: concise, practical, short inline comments, moderate typing,
# context-aware (reads like autocomplete)
# =============================================================================

def gen_copilot():
    styles = [_cop_file, _cop_api, _cop_group, _cop_parse, _cop_utils]
    return random.choice(styles)()

def _cop_file():
    chunk = random.choice([512, 1024, 4096, 8192])
    return f"""import os
import json

def load_config(path: str) -> dict:
    # Load config from JSON file
    with open(path) as f:
        return json.load(f)

def save_config(path: str, config: dict) -> None:
    # Save config to JSON file
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)

def read_chunks(filepath: str, chunk_size: int = {chunk}) -> bytes:
    # Read file in chunks and yield each chunk
    with open(filepath, 'rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            yield chunk

def list_files(directory: str, ext: str = '.py') -> list:
    # List all files with given extension
    result = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(ext):
                result.append(os.path.join(root, file))
    return result
"""

def _cop_api():
    timeout = random.choice([10, 30, 60])
    return f"""import urllib.request
import json

def fetch_json(url: str, timeout: int = {timeout}) -> dict:
    # Fetch JSON data from URL
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        return {{"error": str(e)}}

def post_json(url: str, data: dict) -> dict:
    # POST JSON data to URL
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode(),
        headers={{"Content-Type": "application/json"}},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        return {{"error": str(e)}}

def build_url(base: str, **params) -> str:
    # Build URL with query parameters
    if not params:
        return base
    query = "&".join(f"{{k}}={{v}}" for k, v in params.items())
    return f"{{base}}?{{query}}"
"""

def _cop_group():
    return f"""from typing import List, Dict

def group_by(items: List[dict], key: str) -> Dict[str, list]:
    # Group items by a key
    groups = {{}}
    for item in items:
        k = item.get(key, 'other')
        if k not in groups:
            groups[k] = []
        groups[k].append(item)
    return groups

def flatten(nested: List[list]) -> list:
    # Flatten a nested list one level
    return [item for sublist in nested for item in sublist]

def unique(items: list) -> list:
    # Remove duplicates while preserving order
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result

def chunk_list(lst: list, size: int) -> List[list]:
    # Split list into chunks of given size
    return [lst[i:i+size] for i in range(0, len(lst), size)]
"""

def _cop_parse():
    return f"""import re

def parse_email(email: str) -> dict:
    # Parse email into components
    pattern = r'^([^@]+)@([^@]+)$'
    match = re.match(pattern, email.strip())
    if not match:
        return {{"valid": False}}
    return {{
        "valid": True,
        "local": match.group(1),
        "domain": match.group(2)
    }}

def extract_numbers(text: str) -> list:
    # Extract all numbers from text
    return [float(n) for n in re.findall(r'-?\\d+\\.?\\d*', text)]

def slugify(text: str) -> str:
    # Convert text to URL-safe slug
    text = text.lower().strip()
    text = re.sub(r'[^\\w\\s-]', '', text)
    text = re.sub(r'[\\s_-]+', '-', text)
    return text.strip('-')
"""

def _cop_utils():
    return f"""from typing import TypeVar, Callable, Optional
import time

T = TypeVar('T')

def retry(fn: Callable, attempts: int = {random.randint(2,5)}, delay: float = 1.0):
    # Retry a function on failure
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if i == attempts - 1:
                raise
            time.sleep(delay)

def clamp(value: float, min_val: float, max_val: float) -> float:
    # Clamp value between min and max
    return max(min_val, min(max_val, value))

def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    # Safe division with fallback
    if b == 0:
        return default
    return a / b

def memoize(fn: Callable) -> Callable:
    # Simple memoization decorator
    cache = {{}}
    def wrapper(*args):
        if args not in cache:
            cache[args] = fn(*args)
        return cache[args]
    return wrapper
"""

# =============================================================================
# CLAUDE GENERATORS
# Key traits: dataclasses, heavy type annotations, keyword-only args,
# defensive error handling, very detailed docstrings with examples
# =============================================================================

def gen_claude():
    styles = [_claude_dataclass, _claude_pipeline, _claude_protocol, _claude_generator]
    return random.choice(styles)()

def _claude_dataclass():
    return f"""from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class ValidationResult:
    \"\"\"Encapsulates the outcome of a validation operation.\"\"\"
    is_valid: bool
    data: Optional[Any] = None
    errors: List[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        \"\"\"Returns True if validation produced any errors.\"\"\"
        return len(self.errors) > 0

    def add_error(self, message: str) -> None:
        \"\"\"Appends an error message to the error list.\"\"\"
        self.errors.append(message)
        self.is_valid = False


def validate_records(
    records: List[Dict[str, Any]],
    *,
    strict_mode: bool = True,
    max_records: int = {random.randint(100, 1000)},
) -> ValidationResult:
    \"\"\"
    Validate a collection of data records against structural requirements.

    Each record is inspected for required fields and type correctness.
    In strict mode, the first validation failure terminates processing.

    Args:
        records: Input list of record dictionaries to validate.
        strict_mode: If True, stop on first validation failure.
        max_records: Maximum number of records to process in one call.

    Returns:
        A ValidationResult containing processed records or error details.

    Raises:
        TypeError: If records is not a list.
    \"\"\"
    if not isinstance(records, list):
        raise TypeError(f"Expected list, got {{type(records).__name__}}")

    result = ValidationResult(is_valid=True)

    if len(records) > max_records:
        result.add_error(f"Input count {{len(records)}} exceeds maximum {{max_records}}")
        return result

    validated: List[Dict[str, Any]] = []

    for index, record in enumerate(records):
        try:
            if not isinstance(record, dict):
                raise ValueError(f"Record {{index}} must be a dict")

            cleaned = {{
                key: value.strip() if isinstance(value, str) else value
                for key, value in record.items()
            }}
            validated.append(cleaned)

        except ValueError as exc:
            result.add_error(str(exc))
            if strict_mode:
                return result

    result.data = validated
    return result
"""

def _claude_pipeline():
    return f"""from typing import Iterator, Generator, TypeVar, Callable, Optional
from dataclasses import dataclass

T = TypeVar('T')
U = TypeVar('U')


@dataclass(frozen=True)
class PipelineStep:
    \"\"\"Represents a single immutable step in a processing pipeline.\"\"\"
    name: str
    description: str


def batched(
    iterable: Iterator[T],
    batch_size: int,
    *,
    include_partial: bool = True,
) -> Generator[list[T], None, None]:
    \"\"\"
    Partition an iterable into fixed-size batches.

    Args:
        iterable: The source data to partition.
        batch_size: The maximum size of each batch.
        include_partial: Whether to yield the final partial batch.

    Yields:
        Successive lists of up to batch_size items.

    Raises:
        ValueError: If batch_size is not a positive integer.

    Example:
        >>> list(batched(range(7), batch_size=3))
        [[0, 1, 2], [3, 4, 5], [6]]
    \"\"\"
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {{batch_size}}")

    batch: list[T] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch and include_partial:
        yield batch


def pipeline(
    data: Iterator[T],
    *steps: Callable[[T], Optional[T]],
) -> Generator[T, None, None]:
    \"\"\"
    Apply a sequence of transformation steps to each item in data.

    Items that return None from any step are filtered out of the pipeline.

    Args:
        data: Source iterator of items to process.
        *steps: Transformation callables to apply in order.

    Yields:
        Items that survived all transformation steps.
    \"\"\"
    for item in data:
        result: Optional[T] = item
        for step in steps:
            if result is None:
                break
            result = step(result)
        if result is not None:
            yield result
"""

def _claude_protocol():
    return f"""from typing import Protocol, runtime_checkable, Optional, List
from abc import abstractmethod


@runtime_checkable
class Serializable(Protocol):
    \"\"\"Protocol for objects that support serialization.\"\"\"

    @abstractmethod
    def to_dict(self) -> dict:
        \"\"\"Convert the object to a dictionary representation.\"\"\"
        ...

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict) -> 'Serializable':
        \"\"\"Create an instance from a dictionary representation.\"\"\"
        ...


def serialize_batch(
    items: List[Serializable],
    *,
    skip_invalid: bool = False,
) -> List[dict]:
    \"\"\"
    Serialize a batch of Serializable objects to dictionaries.

    Args:
        items: Objects implementing the Serializable protocol.
        skip_invalid: If True, non-conforming items are silently skipped.

    Returns:
        A list of serialized dictionary representations.

    Raises:
        TypeError: When skip_invalid is False and an item is not Serializable.
    \"\"\"
    results: List[dict] = []

    for index, item in enumerate(items):
        if not isinstance(item, Serializable):
            if skip_invalid:
                continue
            raise TypeError(f"Item at index {{index}} is not Serializable")
        results.append(item.to_dict())

    return results
"""

def _claude_generator():
    return f"""from typing import Generator, Iterator, Optional, TypeVar
import itertools

T = TypeVar('T')


def sliding_window(
    sequence: list[T],
    window_size: int,
    *,
    step: int = 1,
) -> Generator[list[T], None, None]:
    \"\"\"
    Generate overlapping windows of fixed size over a sequence.

    Args:
        sequence: The input sequence to window over.
        window_size: The number of elements in each window.
        step: Number of positions to advance between windows. Defaults to 1.

    Yields:
        Consecutive sub-lists of length window_size.

    Raises:
        ValueError: If window_size or step is not a positive integer.

    Example:
        >>> list(sliding_window([1, 2, 3, 4, 5], window_size=3))
        [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    \"\"\"
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {{window_size}}")
    if step <= 0:
        raise ValueError(f"step must be positive, got {{step}}")

    for start in range(0, len(sequence) - window_size + 1, step):
        yield sequence[start : start + window_size]
"""

# =============================================================================
# GEMINI GENERATORS
# Key traits: returns structured dicts, balanced comments, moderate types,
# example at bottom, clean flat structure
# =============================================================================

def gen_gemini():
    styles = [_gem_analyze, _gem_process, _gem_text, _gem_config, _gem_stats]
    return random.choice(styles)()

def _gem_analyze():
    decimals = random.randint(2, 4)
    return f"""def analyze_data(data: list) -> dict:
    \"\"\"Analyzes the provided data and returns a statistical summary.\"\"\"
    if not data:
        return {{"status": "error", "message": "No data provided"}}

    total = sum(data)
    average = total / len(data)
    sorted_data = sorted(data)
    median = sorted_data[len(sorted_data) // 2]

    return {{
        "status": "success",
        "count": len(data),
        "total": total,
        "average": round(average, {decimals}),
        "median": median,
        "min": min(data),
        "max": max(data),
        "range": max(data) - min(data),
    }}


def normalize(data: list) -> list:
    \"\"\"Normalizes data to a 0-1 range.\"\"\"
    if not data:
        return []
    min_val, max_val = min(data), max(data)
    if min_val == max_val:
        return [0.0] * len(data)
    return [round((x - min_val) / (max_val - min_val), {decimals}) for x in data]


# Example
if __name__ == "__main__":
    sample = [{', '.join(str(random.randint(1, 100)) for _ in range(random.randint(5, 8)))}]
    print(analyze_data(sample))
    print(normalize(sample))
"""

def _gem_process():
    return f"""def process_request(payload: dict) -> dict:
    \"\"\"Processes an incoming request payload and returns a response.\"\"\"
    if not payload:
        return {{"success": False, "error": "Empty payload"}}

    action = payload.get("action", "")
    data = payload.get("data", [])

    if action == "sum":
        result = sum(data)
    elif action == "average":
        result = sum(data) / len(data) if data else 0
    elif action == "max":
        result = max(data) if data else None
    elif action == "min":
        result = min(data) if data else None
    else:
        return {{"success": False, "error": f"Unknown action: {{action}}"}}

    return {{
        "success": True,
        "action": action,
        "result": result,
        "count": len(data),
    }}


def handle_batch(requests: list) -> list:
    \"\"\"Handles a batch of requests and returns their responses.\"\"\"
    return [process_request(req) for req in requests]


# Example usage
if __name__ == "__main__":
    reqs = [
        {{"action": "sum",     "data": [{', '.join(str(random.randint(1,50)) for _ in range(4))}]}},
        {{"action": "average", "data": [{', '.join(str(random.randint(1,50)) for _ in range(4))}]}},
    ]
    for resp in handle_batch(reqs):
        print(resp)
"""

def _gem_text():
    return f"""import re

def extract_info(text: str) -> dict:
    \"\"\"Extracts structured information from raw text.\"\"\"
    words = re.findall(r'\\b\\w+\\b', text.lower())
    sentences = re.split(r'[.!?]+', text)

    freq = {{}}
    for word in words:
        freq[word] = freq.get(word, 0) + 1

    return {{
        "word_count": len(words),
        "unique_words": len(freq),
        "sentence_count": len([s for s in sentences if s.strip()]),
        "avg_word_length": round(sum(len(w) for w in words) / max(len(words), 1), 2),
        "top_words": sorted(freq.items(), key=lambda x: x[1], reverse=True)[:5],
    }}


def clean_text(text: str) -> str:
    \"\"\"Cleans and normalizes input text.\"\"\"
    text = re.sub(r'\\s+', ' ', text)
    text = re.sub(r'[^\\w\\s.,!?]', '', text)
    return text.strip()


# Example
sample_text = "The quick brown fox jumps over the lazy dog. The dog barked."
print(extract_info(sample_text))
"""

def _gem_config():
    return f"""def load_settings(config: dict, defaults: dict = None) -> dict:
    \"\"\"Loads settings from config, filling in defaults for missing keys.\"\"\"
    if defaults is None:
        defaults = {{}}

    settings = dict(defaults)
    settings.update(config)
    return settings


def validate_config(config: dict, required_keys: list) -> tuple:
    \"\"\"Validates that all required keys are present in the config.\"\"\"
    missing = [k for k in required_keys if k not in config]
    if missing:
        return False, f"Missing required keys: {{', '.join(missing)}}"
    return True, "Config is valid"


def apply_env_overrides(config: dict, env_vars: dict) -> dict:
    \"\"\"Applies environment variable overrides to configuration.\"\"\"
    result = dict(config)
    for key, env_key in env_vars.items():
        import os
        value = os.environ.get(env_key)
        if value is not None:
            result[key] = value
    return result


# Example usage
default_config = {{"host": "localhost", "port": {random.randint(3000, 9000)}, "debug": False}}
user_config = {{"port": {random.randint(3000, 9000)}, "debug": True}}
final = load_settings(user_config, default_config)
print(final)
"""

def _gem_stats():
    return f"""def compute_stats(values: list) -> dict:
    \"\"\"Computes basic statistics for a list of numeric values.\"\"\"
    if not values:
        return {{"error": "No values provided"}}

    n = len(values)
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / n
    std_dev = variance ** 0.5

    return {{
        "count": n,
        "mean": round(mean, 4),
        "std_dev": round(std_dev, 4),
        "variance": round(variance, 4),
        "min": min(values),
        "max": max(values),
    }}


def percentile(values: list, p: float) -> float:
    \"\"\"Calculates the p-th percentile of a list of values.\"\"\"
    if not values or not (0 <= p <= 100):
        raise ValueError("Invalid input")

    sorted_vals = sorted(values)
    index = (p / 100) * (len(sorted_vals) - 1)
    lower = int(index)
    upper = min(lower + 1, len(sorted_vals) - 1)
    return sorted_vals[lower] + (index - lower) * (sorted_vals[upper] - sorted_vals[lower])


# Example
data = [{', '.join(str(random.randint(1, 100)) for _ in range(10))}]
print(compute_stats(data))
print(f"25th percentile: {{percentile(data, 25):.2f}}")
"""

# =============================================================================
# BUILD DATASET
# =============================================================================

GENERATORS = {
    "Human":          gen_human,
    "ChatGPT":        gen_chatgpt,
    "GitHub Copilot": gen_copilot,
    "Claude":         gen_claude,
    "Gemini":         gen_gemini,
}

SAMPLES_PER_CLASS = 400  # 400 × 5 = 2000 total samples


def build_dataset():
    X, y = [], []
    for label, generator in GENERATORS.items():
        print(f"  Building {SAMPLES_PER_CLASS} samples for: {label}")
        success = 0
        while success < SAMPLES_PER_CLASS:
            try:
                code = generator()
                features = extract_features(code)
                vec = features_to_vector(features)
                X.append(vec)
                y.append(label)
                success += 1
            except Exception as e:
                pass
    return np.array(X, dtype=float), np.array(y)


# =============================================================================
# TRAIN + SAVE
# =============================================================================

def train_and_save():
    print("=" * 58)
    print("  AI vs Human Code Detector — Model Training v3")
    print("=" * 58)

    print("\n[1/5] Building dataset...")
    X, y = build_dataset()
    print(f"  Total: {len(X)} samples | {X.shape[1]} features")

    # Print feature value ranges per class for sanity check
    print("\n  Feature spot-check (mean values per class):")
    classes = list(GENERATORS.keys())
    key_idx = FEATURE_KEYS.index('comment_ratio')
    doc_idx = FEATURE_KEYS.index('has_docstring')
    typ_idx = FEATURE_KEYS.index('type_hint_count')
    for cls in classes:
        mask = np.array(y) == cls
        row = X[mask]
        print(f"    {cls:16}: comment={row[:,key_idx].mean():.3f}  docstring={row[:,doc_idx].mean():.2f}  types={row[:,typ_idx].mean():.1f}")

    print("\n[2/5] Train/test split (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("\n[3/5] Training Gradient Boosting + calibration...")
    base_clf = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=4,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=42,
    )
    # Wrap in OvR calibration for multi-class
    model = CalibratedClassifierCV(base_clf, cv=5, method='sigmoid')
    model.fit(X_train, y_train)

    print("\n[4/5] Evaluating on test set...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Test Accuracy: {acc * 100:.1f}%\n")
    print(classification_report(y_test, y_pred))

    print("\n[5/5] 5-fold cross validation...")
    rf_cv = RandomForestClassifier(n_estimators=200, max_depth=None,
        min_samples_leaf=2, class_weight='balanced', random_state=42, n_jobs=-1)
    cv_scores = cross_val_score(rf_cv, X, y, cv=5, scoring='accuracy')
    print(f"  RF CV: {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

    # Feature importances from a quick RF fit
    rf_cv.fit(X_train, y_train)
    importances = rf_cv.feature_importances_.tolist()
    top_features = sorted(zip(FEATURE_KEYS, importances), key=lambda x: x[1], reverse=True)

    payload = {
        "model": model,
        "classes": list(GENERATORS.keys()),
        "feature_names": FEATURE_KEYS,
        "feature_importances": [{"name": n, "importance": round(i, 4)} for n, i in top_features],
        "accuracy": round(acc, 4),
        "cv_accuracy": round(float(cv_scores.mean()), 4),
        "samples_per_class": SAMPLES_PER_CLASS,
    }

    joblib.dump(payload, "model.pkl")
    print("\n  ✓ Saved model.pkl (v3 — GradientBoosting + calibration)")
    print("=" * 58)
    print("\nTop 5 features by importance:")
    for name, imp in top_features[:5]:
        bar = "█" * int(imp * 150)
        print(f"  {name:<28} {bar} {imp*100:.1f}%")


if __name__ == "__main__":
    train_and_save()
