"""
feature_extractor.py
--------------------
Extracts ~20 hand-crafted, explainable features from a code snippet.
No ML here — pure Python (re + ast).

Each feature is designed to capture a stylistic pattern that differs
between human-written code and various AI generators.
"""

import re
import ast
import math


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _count_pattern(pattern, text):
    return len(re.findall(pattern, text))


def _get_lines(code):
    return code.splitlines()


def _non_empty_lines(lines):
    return [l for l in lines if l.strip()]


def _is_snake_case(name):
    return bool(re.match(r'^[a-z][a-z0-9_]*$', name))


def _is_camel_case(name):
    return bool(re.match(r'^[a-z][a-zA-Z0-9]+$', name)) and any(c.isupper() for c in name)


# ─────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────

def extract_features(code: str) -> dict:
    """
    Given a code string, return a dictionary of numeric features.
    These features are fed to the Random Forest classifier.
    """
    lines = _get_lines(code)
    non_empty = _non_empty_lines(lines)
    total_lines = max(len(lines), 1)
    total_non_empty = max(len(non_empty), 1)

    # ── 1. Average line length ──────────────────────────────────────────────
    # AI-generated code tends to have more uniform, moderately long lines.
    avg_line_length = sum(len(l) for l in non_empty) / total_non_empty

    # ── 2. Comment ratio ────────────────────────────────────────────────────
    # Multi-language comment markers: # (Python/R/Bash), // (JS/C/Java), /* (block), -- (SQL)
    comment_lines = [l for l in lines if l.strip().startswith(('#', '//', '/*', '*', '--', "'''", '"""'))]
    comment_ratio = len(comment_lines) / total_lines

    # ── 3. Inline comment ratio ─────────────────────────────────────────────
    inline_comments = len(re.findall(r'[^\s#/*-].*(?:#|//|--)\s*.+', code))
    inline_comment_ratio = inline_comments / total_non_empty

    # ── 4 & 5. Docstring / Header Banner Blocks ─────────────────────────────
    # ChatGPT and Claude generate docstrings; Gemini and tutorial outputs generate banner headers (# ===)
    py_docstrings = len(re.findall(r'""".*?"""', code, re.DOTALL)) + len(re.findall(r"'''.*?'''", code, re.DOTALL))
    has_py_docstring = 1 if py_docstrings > 0 else 0
    banner_count = len(re.findall(r'^[ \t]*(?:#|//|/\*)[ \t]*[=\-]{4,}', code, re.MULTILINE))
    multi_block = len(re.findall(r'/\*.*?\*/', code, re.DOTALL))
    numbered_headers = len(re.findall(r'^[ \t]*(?:#|//)\s*(?:\d+\.|\bStep\s+\d+:|\bSection\b)', code, re.MULTILINE | re.IGNORECASE))

    has_docstring = 1 if (has_py_docstring or banner_count >= 1 or multi_block >= 1 or numbered_headers >= 1) else 0
    docstring_count = py_docstrings + multi_block + (1 if banner_count >= 1 else 0) + (1 if numbered_headers >= 1 else 0)

    # ── 6. Type hint usage ──────────────────────────────────────────────────
    # Multi-language type hints (Python : int, TypeScript : number, C/Java int x)
    type_hint_count = _count_pattern(r':\s*(?:str|int|float|bool|list|dict|tuple|Optional|Union|Any|List|Dict|string|number|boolean)\b', code)
    type_hint_count += _count_pattern(r'\b(?:int|float|double|char|void|bool|String|long)\s+[a-zA-Z_]\w*\s*(?:=|[;,\)])', code)
    has_type_hints = 1 if type_hint_count > 0 else 0

    # ── 7. Blank line ratio ─────────────────────────────────────────────────
    # AI inserts consistent blank lines for readability.
    blank_lines = total_lines - total_non_empty
    blank_line_ratio = blank_lines / total_lines

    # ── 8. Try/except density ───────────────────────────────────────────────
    # Multi-language error handling (try/except, try/catch, tryCatch)
    try_count = len(re.findall(r'\b(?:try\s*[:{]|tryCatch\b)', code))
    except_count = len(re.findall(r'\b(?:except\b|catch\b)', code))
    try_except_ratio = (try_count + except_count) / total_non_empty

    # ── 9. Function count ───────────────────────────────────────────────────
    # Multi-language function declarations (def, function, func, fn, <- function, =>)
    function_defs = len(re.findall(r'\bdef\s+\w+|\bfunction\s+\w+|\bfunc\s+\w+|\bfn\s+\w+|\w+\s*<-\s*function|\bconst\s+\w+\s*=\s*\([^)]*\)\s*=>', code))

    # ── 10. Average variable name length ────────────────────────────────────
    # Extracts variable names from assignments in Python (=), R (<-, :=), JS/TS (=)
    var_names = re.findall(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|<-|:=)', code)
    keywords = {'True', 'False', 'None', 'self', 'cls', 'if', 'while', 'for', 'return', 'dim', 'in', 'c', 'as'}
    var_names = [v for v in var_names if v not in keywords and len(v) > 0]
    avg_var_name_length = (sum(len(v) for v in var_names) / len(var_names)) if var_names else 5.0

    # ── 11. Magic number count ──────────────────────────────────────────────
    # Unexplained numeric literals — humans leave these; AI tends to name them.
    magic_numbers = _count_pattern(r'(?<!["\'\w])(?<!\w\.)\b(?!0\b)(?!1\b)[2-9]\d*\b', code)

    # ── 12. Max nesting depth ───────────────────────────────────────────────
    # Humans often write deeply nested code; AI flattens it.
    max_depth = 0
    for line in lines:
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        depth = indent // 4
        if depth > max_depth:
            max_depth = depth

    # ── 13. Assert statement count ──────────────────────────────────────────
    assert_count = _count_pattern(r'\b(?:assert|stopifnot)\b', code)

    # ── 14. List/dict/set comprehension & functional map count ──────────────
    comprehension_count = _count_pattern(r'\[.+\bfor\b.+\bin\b|\{.+\bfor\b.+\bin\b|\b(?:sapply|lapply|vapply|map)\s*\(', code)

    # ── 15. Lambda count ────────────────────────────────────────────────────
    lambda_count = _count_pattern(r'\blambda\b|=>|\\\([a-zA-Z0-9_, ]*\)', code)

    # ── 16. snake_case & camel_case ratios ──────────────────────────────────
    all_identifiers = re.findall(r'\b([a-zA-Z_][a-zA-Z0-9_]{2,})\b', code)
    if all_identifiers:
        snake_ratio = sum(1 for i in all_identifiers if _is_snake_case(i)) / len(all_identifiers)
        camel_ratio = sum(1 for i in all_identifiers if _is_camel_case(i)) / len(all_identifiers)
    else:
        snake_ratio = 0.5
        camel_ratio = 0.1

    # ── 17. Return type annotations ─────────────────────────────────────────
    return_annotations = len(re.findall(r'\)\s*(?:->|:)\s*\w+', code))

    # ── 18. Print statement usage (debugging style) ──────────────────────────
    print_count = len(re.findall(r'\b(?:print|cat|console\.log|println|printf)\s*\(', code))
    print_ratio = print_count / total_non_empty

    # ── 19. F-string / template string usage ────────────────────────────────
    fstring_count = len(re.findall(r'\bf["\']|`[^`]*\${[^}]+}[^`]*`', code))

    # ── 20. Code length (log-scaled) ────────────────────────────────────────
    code_length_log = math.log1p(len(code))

    return {
        "avg_line_length": round(avg_line_length, 3),
        "comment_ratio": round(comment_ratio, 3),
        "inline_comment_ratio": round(inline_comment_ratio, 3),
        "has_docstring": has_docstring,
        "docstring_count": docstring_count,
        "has_type_hints": has_type_hints,
        "type_hint_count": type_hint_count,
        "blank_line_ratio": round(blank_line_ratio, 3),
        "try_except_ratio": round(try_except_ratio, 3),
        "function_count": function_defs,
        "avg_var_name_length": round(avg_var_name_length, 3),
        "magic_number_count": magic_numbers,
        "max_nesting_depth": max_depth,
        "assert_count": assert_count,
        "comprehension_count": comprehension_count,
        "lambda_count": lambda_count,
        "snake_case_ratio": round(snake_ratio, 3),
        "camel_case_ratio": round(camel_ratio, 3),
        "return_annotations": return_annotations,
        "print_ratio": round(print_ratio, 3),
        "fstring_count": fstring_count,
        "code_length_log": round(code_length_log, 3),
    }


def features_to_vector(features: dict) -> list:
    """Convert the features dict to an ordered list for the ML model."""
    keys = [
        "avg_line_length", "comment_ratio", "inline_comment_ratio",
        "has_docstring", "docstring_count", "has_type_hints", "type_hint_count",
        "blank_line_ratio", "try_except_ratio", "function_count",
        "avg_var_name_length", "magic_number_count", "max_nesting_depth",
        "assert_count", "comprehension_count", "lambda_count",
        "snake_case_ratio", "camel_case_ratio", "return_annotations",
        "print_ratio", "fstring_count", "code_length_log",
    ]
    return [features[k] for k in keys]
