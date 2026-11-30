/**
 * app.js — CodeSense shared JavaScript
 * Handles: analyze API call, result rendering, sample loading
 */

const API_BASE = 'http://localhost:5001';

// ── Class config ───────────────────────────────────────────────────────────
const CLASS_CONFIG = {
  'Human':          { icon: '👤', color: '#7C9E87',  cssClass: 'human'   },
  'ChatGPT':        { icon: '💬', color: '#74A99C',  cssClass: 'chatgpt' },
  'GitHub Copilot': { icon: '🤖', color: '#7B8CC4',  cssClass: 'copilot' },
  'Claude':         { icon: '🧠', color: '#C49A8A',  cssClass: 'claude'  },
  'Gemini':         { icon: '✨', color: '#C4A84A',  cssClass: 'gemini'  },
};

// ── Sample code snippets ───────────────────────────────────────────────────
const SAMPLES = {
  human: `# quick calculation
def calc(data):
    res = []
    for i in range(len(data)):
        if data[i] > 50:
            res.append(data[i] * 2)
    return res

nums = [10, 75, 23, 88, 5, 120, 34]
print(calc(nums))
print("total:", len(calc(nums)))
`,

  chatgpt: `from typing import List, Optional

def process_data(items: List[str], max_length: int = 10) -> Optional[str]:
    """
    Validate and process a list of string items.

    Args:
        items (List[str]): The input list of strings to process.
        max_length (int): Maximum allowed string length. Defaults to 10.

    Returns:
        Optional[str]: The first valid item, or None if none found.
    """
    # Filter items based on the maximum length constraint
    valid_items = [item for item in items if len(item) <= max_length]

    # Return the first valid item if any exist
    if valid_items:
        return valid_items[0]

    # Return None if no valid items were found
    return None

# Example usage demonstrating the function behavior
if __name__ == "__main__":
    sample_data = ["hello", "world", "this_is_long", "ok"]
    result = process_data(sample_data)
    print(f"Result: {result}")
`,

  copilot: `def load_data(filepath: str) -> list:
    # Read all lines from file
    with open(filepath, 'r') as f:
        return [line.strip() for line in f if line.strip()]

def save_data(filepath: str, data: list) -> None:
    # Write data to file
    with open(filepath, 'w') as f:
        for item in data:
            f.write(str(item) + '\\n')

def group_by_key(items: list, key: str) -> dict:
    # Group items by a specific key
    groups = {}
    for item in items:
        k = item.get(key, 'unknown')
        if k not in groups:
            groups[k] = []
        groups[k].append(item)
    return groups
`,

  claude: `from typing import Optional, List, Dict, Any
from dataclasses import dataclass


@dataclass
class ValidationResult:
    """Represents the outcome of a data validation operation."""
    is_valid: bool
    data: Optional[Any]
    error_message: Optional[str] = None


def validate_and_process(
    raw_records: List[Dict[str, Any]],
    *,
    strict_mode: bool = False,
    max_records: int = 500,
) -> ValidationResult:
    """
    Validate and transform a collection of data records.

    Args:
        raw_records: Input list of dictionaries to process.
        strict_mode: Raise on first validation error if True.
        max_records: Maximum records to process per call.

    Returns:
        A ValidationResult with processed data or error details.

    Raises:
        ValueError: When strict_mode is True and validation fails.
    """
    if not raw_records:
        return ValidationResult(is_valid=False, data=None, error_message="Input is empty")

    if len(raw_records) > max_records:
        return ValidationResult(
            is_valid=False,
            data=None,
            error_message=f"Exceeds maximum of {max_records} records"
        )

    processed: List[Dict[str, Any]] = []
    for index, record in enumerate(raw_records):
        try:
            if not isinstance(record, dict):
                raise ValueError(f"Record {index} must be a dictionary")
            processed.append({k: str(v).strip() if isinstance(v, str) else v
                              for k, v in record.items()})
        except ValueError as e:
            if strict_mode:
                raise
            return ValidationResult(is_valid=False, data=None, error_message=str(e))

    return ValidationResult(is_valid=True, data=processed)
`,

  gemini: `def analyze_data(data):
    """Analyzes the provided data and returns a summary dictionary."""
    if not data:
        return {"status": "error", "message": "No data provided"}

    total = sum(data)
    average = total / len(data)
    max_val = max(data)
    min_val = min(data)

    return {
        "status": "success",
        "total": total,
        "average": round(average, 2),
        "max": max_val,
        "min": min_val,
        "count": len(data)
    }

def process_request(text: str) -> dict:
    """Process the input text and extract basic statistics."""
    words = text.lower().split()
    word_freq = {}
    for word in words:
        word_freq[word] = word_freq.get(word, 0) + 1

    return {
        "word_count": len(words),
        "unique_words": len(word_freq),
        "top_words": sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:5]
    }

# Example usage
data_points = [23, 45, 12, 88, 56, 34]
result = analyze_data(data_points)
print(result)
`,
};

// ── Load sample ────────────────────────────────────────────────────────────
function loadSample(type) {
  const input = document.getElementById('code-input');
  if (!input) return;
  input.value = SAMPLES[type] || '';
  input.dispatchEvent(new Event('input'));
  // Scroll textarea into view
  input.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// ── Analyze ────────────────────────────────────────────────────────────────
async function analyzeCode() {
  const input   = document.getElementById('code-input');
  const btn     = document.getElementById('analyze-btn');
  const btnText = document.getElementById('btn-text');
  const spinner = document.getElementById('btn-spinner');
  const errMsg  = document.getElementById('error-msg');
  const resultSection = document.getElementById('result-section');

  if (!input) return;
  const code = input.value.trim();

  if (!code) {
    showError('Please paste some code first.');
    return;
  }

  // Loading state
  btn.disabled = true;
  btnText.textContent = 'Analyzing…';
  spinner.style.display = 'inline-block';
  errMsg.style.display = 'none';
  if (resultSection) resultSection.classList.remove('visible');

  try {
    const res = await fetch(`${API_BASE}/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ code }),
      signal: AbortSignal.timeout(10000),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || 'Server error');
    }

    const data = await res.json();
    renderResult(data);

  } catch (err) {
    if (err.name === 'TimeoutError' || err.name === 'AbortError') {
      showError('Request timed out. Make sure the Flask backend is running on port 5000.');
    } else if (err.message.includes('fetch') || err.message.includes('Failed')) {
      showError('Cannot reach the backend. Start it with: python app.py (in the backend folder)');
    } else {
      showError(err.message);
    }
  } finally {
    btn.disabled = false;
    btnText.textContent = 'Analyze Code';
    spinner.style.display = 'none';
  }
}

// ── Render result ──────────────────────────────────────────────────────────
function renderResult(data) {
  const cfg = CLASS_CONFIG[data.label] || { icon: '❓', color: '#888', cssClass: '' };

  // Winner banner
  const winnerIcon = document.getElementById('winner-icon');
  const winnerName = document.getElementById('winner-name');
  const confPct    = document.getElementById('confidence-pct');

  if (winnerIcon) winnerIcon.textContent = cfg.icon;
  if (winnerName) winnerName.textContent = data.label;
  if (confPct)    confPct.textContent = Math.round(data.confidence * 100) + '%';

  // Confidence bars
  renderConfidenceBars(data.all_scores);

  // Reasons
  renderReasons(data.top_reasons);

  // Features grid
  renderFeaturesGrid(data.features);

  // Show results
  const section = document.getElementById('result-section');
  if (section) {
    section.classList.add('visible');
    section.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

// ── Confidence bars ────────────────────────────────────────────────────────
function renderConfidenceBars(scores) {
  const container = document.getElementById('confidence-bars');
  if (!container) return;
  container.innerHTML = '';

  scores.forEach(s => {
    const cfg = CLASS_CONFIG[s.label] || { color: '#888', cssClass: '' };
    const pct = Math.round(s.probability * 100);
    const row = document.createElement('div');
    row.className = 'confidence-row';
    row.innerHTML = `
      <div class="confidence-label">${s.label}</div>
      <div class="confidence-track">
        <div class="confidence-fill fill--${cfg.cssClass}" data-pct="${pct}" style="width:0%"></div>
      </div>
      <div class="confidence-pct">${pct}%</div>
    `;
    container.appendChild(row);
  });

  // Animate bars with a slight delay
  requestAnimationFrame(() => {
    setTimeout(() => {
      container.querySelectorAll('.confidence-fill').forEach(el => {
        el.style.width = el.dataset.pct + '%';
      });
    }, 50);
  });
}

// ── Reasons ────────────────────────────────────────────────────────────────
function renderReasons(reasons) {
  const container = document.getElementById('reasons-list');
  if (!container) return;
  container.innerHTML = '';

  reasons.forEach(r => {
    const row = document.createElement('div');
    row.className = 'reason-row';
    row.innerHTML = `
      <div class="reason-name">${r.feature}</div>
      <div class="reason-val">${r.value}</div>
      <div class="reason-imp">${(r.importance * 100).toFixed(1)}% weight</div>
    `;
    container.appendChild(row);
  });
}

// ── Features grid ──────────────────────────────────────────────────────────
function renderFeaturesGrid(features) {
  const container = document.getElementById('features-grid');
  if (!container) return;
  container.innerHTML = '';

  const NICE_NAMES = {
    avg_line_length:      'Avg Line Length',
    comment_ratio:        'Comment Ratio',
    inline_comment_ratio: 'Inline Comments',
    has_docstring:        'Has Docstring',
    docstring_count:      'Docstring Count',
    has_type_hints:       'Has Type Hints',
    type_hint_count:      'Type Hint Count',
    blank_line_ratio:     'Blank Line Ratio',
    try_except_ratio:     'Try/Except Ratio',
    function_count:       'Function Count',
    avg_var_name_length:  'Avg Var Name Len',
    magic_number_count:   'Magic Numbers',
    max_nesting_depth:    'Max Nesting Depth',
    assert_count:         'Assert Count',
    comprehension_count:  'Comprehensions',
    lambda_count:         'Lambdas',
    snake_case_ratio:     'snake_case Ratio',
    camel_case_ratio:     'camelCase Ratio',
    return_annotations:   'Return Annotations',
    print_ratio:          'Print Ratio',
    fstring_count:        'F-strings',
    code_length_log:      'Code Length (log)',
  };

  Object.entries(features).forEach(([key, val]) => {
    const chip = document.createElement('div');
    chip.className = 'feature-chip';
    chip.innerHTML = `
      <div class="feature-chip-name">${NICE_NAMES[key] || key}</div>
      <div class="feature-chip-value">${typeof val === 'number' ? val.toFixed(3) : val}</div>
    `;
    container.appendChild(chip);
  });
}

// ── Error helper ───────────────────────────────────────────────────────────
function showError(msg) {
  const el = document.getElementById('error-msg');
  if (!el) return;
  el.textContent = '⚠️ ' + msg;
  el.style.display = 'block';
}

// ── Wire up analyze button ─────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const btn = document.getElementById('analyze-btn');
  if (btn) btn.addEventListener('click', analyzeCode);
});
