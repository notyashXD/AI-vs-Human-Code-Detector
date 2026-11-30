#!/usr/bin/env python3
"""
read_papers.py
Extract text from all ScienceDirect PDFs and find the ones relevant to AI code detection.
"""
import os
import sys

PDF_DIR = "/Users/notyashxd/Downloads/ScienceDirect_articles_21Sep2026_03-40-57.499"

try:
    from pdfminer.high_level import extract_text
    HAS_PDFMINER = True
except ImportError:
    HAS_PDFMINER = False
    print("pdfminer not available, trying fallback...")

KEYWORDS = [
    'code', 'python', 'chatgpt', 'copilot', 'claude', 'gemini', 'ai-generated',
    'human-written', 'detection', 'classification', 'machine learning',
    'feature', 'token', 'ast', 'indentation', 'comment', 'docstring',
    'programming', 'snippet', 'source code', 'stylometric'
]

def extract_text_from_pdf(path):
    if HAS_PDFMINER:
        try:
            return extract_text(path)
        except Exception as e:
            return ""
    return ""

def is_relevant(text):
    text_lower = text.lower()
    hits = sum(1 for kw in KEYWORDS if kw in text_lower)
    return hits >= 3

results = []
pdfs = sorted(f for f in os.listdir(PDF_DIR) if f.endswith('.pdf'))
print(f"Scanning {len(pdfs)} PDFs...")

for pdf in pdfs:
    path = os.path.join(PDF_DIR, pdf)
    text = extract_text_from_pdf(path)
    if is_relevant(text):
        # Print first 4000 chars of relevant papers
        print(f"\n{'='*60}")
        print(f"RELEVANT: {pdf}")
        print('='*60)
        print(text[:6000])
        results.append(pdf)

print(f"\n\nFound {len(results)} relevant papers:")
for r in results:
    print(f"  - {r}")
