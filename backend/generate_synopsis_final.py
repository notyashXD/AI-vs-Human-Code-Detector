"""
Full Synopsis Generator – AI vs Human Code Detector
Generates a comprehensive, well-structured Word document with all diagrams embedded.
"""
import docx
from docx.shared import Inches, Pt, RGBColor, Mm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement, ns
import os

doc = docx.Document()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────────────────────────────────────
section = doc.sections[0]
section.page_width  = Mm(210)
section.page_height = Mm(297)
section.top_margin    = Inches(1.2)
section.bottom_margin = Inches(0.9)
section.left_margin   = Inches(1.2)
section.right_margin  = Inches(0.9)

# ─────────────────────────────────────────────────────────────────────────────
# STYLES
# ─────────────────────────────────────────────────────────────────────────────
normal = doc.styles['Normal']
normal.font.name = 'Metropolis'
normal.font.size = Pt(12)
normal.paragraph_format.alignment    = WD_ALIGN_PARAGRAPH.JUSTIFY
normal.paragraph_format.line_spacing = 1.5
# 2-line paragraph spacing = approximately 24pt at 12pt font
normal.paragraph_format.space_after  = Pt(24)

def _add_custom_style(name, size, bold, color=None):
    s = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    s.base_style = doc.styles['Normal']
    s.font.name  = 'Metropolis'
    s.font.size  = Pt(size)
    s.font.bold  = bold
    if color:
        s.font.color.rgb = RGBColor(*color)
    s.paragraph_format.line_spacing = 1.5
    s.paragraph_format.space_after  = Pt(12)
    s.paragraph_format.space_before = Pt(6)
    return s

_add_custom_style('SynHead', 14, True, (26, 35, 126))   # navy
_add_custom_style('SynSub',  12, True, (33, 71, 131))   # blue
_add_custom_style('FigCaption', 10, False, (80, 80, 80))

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def h1(text):
    doc.add_paragraph(text, style='SynHead')

def h2(text):
    doc.add_paragraph(text, style='SynSub')

def para(text):
    doc.add_paragraph(text)

def bullet(text, level=0):
    p = doc.add_paragraph(text, style='List Bullet')
    p.paragraph_format.left_indent = Inches(0.3 * (level + 1))
    p.paragraph_format.space_after = Pt(6)

def numbered(text, level=0):
    p = doc.add_paragraph(text, style='List Number')
    p.paragraph_format.left_indent = Inches(0.3 * (level + 1))
    p.paragraph_format.space_after = Pt(6)

def centered(text, bold=False, size=12):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.bold = bold
    r.font.name = 'Metropolis'
    r.font.size = Pt(size)
    return p

def caption(text):
    p = doc.add_paragraph(text, style='FigCaption')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

def embed_image(path, width=Inches(5.5), caption_text=''):
    if os.path.exists(path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        r.add_picture(path, width=width)
    if caption_text:
        caption(caption_text)

def page_break():
    doc.add_page_break()

def add_page_number(run):
    # begin
    fc1 = OxmlElement('w:fldChar')
    fc1.set(ns.qn('w:fldCharType'), 'begin')
    run._r.append(fc1)
    # instruction
    instr = OxmlElement('w:instrText')
    instr.set(ns.qn('xml:space'), 'preserve')
    instr.text = 'PAGE'
    run._r.append(instr)
    # separate
    fc2 = OxmlElement('w:fldChar')
    fc2.set(ns.qn('w:fldCharType'), 'separate')
    run._r.append(fc2)
    # end
    fc3 = OxmlElement('w:fldChar')
    fc3.set(ns.qn('w:fldCharType'), 'end')
    run._r.append(fc3)

# Footer – page number right aligned on every section
for sec in doc.sections:
    footer = sec.footer
    fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    fp.clear()  # remove any existing content
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.paragraph_format.space_after = Pt(0)
    fp_run = fp.add_run()
    fp_run.font.name = 'Metropolis'
    fp_run.font.size = Pt(11)
    add_page_number(fp_run)

# ─────────────────────────────────────────────────────────────────────────────
# COVER PAGE  (no page number on cover — suppress via first-page-different)
# ─────────────────────────────────────────────────────────────────────────────

# Suppress footer on cover page only
doc.sections[0].different_first_page_header_footer = True

def cover_line(text, bold=False, size=12, space_after=Pt(10)):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after  = space_after
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    r.bold = bold
    r.font.name = 'Metropolis'
    r.font.size = Pt(size)
    return p

# ── LOGO at very top ──
LOGO = '/tmp/docx_extract2/word/media/image1.png'
if os.path.exists(LOGO):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after  = Pt(6)
    p.add_run().add_picture(LOGO, width=Inches(2.0))
else:
    cover_line('[MEDICAPS UNIVERSITY LOGO]', bold=True, size=11)

# ── University name ──
cover_line('MEDICAPS UNIVERSITY, INDORE', bold=True, size=14, space_after=Pt(4))
cover_line('Department of Computer Science & Engineering', bold=False, size=12, space_after=Pt(14))

# ── Divider ──
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(14)
p.add_run('─' * 65).font.size = Pt(10)

# ── Synopsis label ──
cover_line('A SYNOPSIS FOR MINOR PROJECT', bold=True, size=13, space_after=Pt(6))
cover_line('BACHELOR OF COMPUTER APPLICATION (BCA – 5th Semester)', bold=False, size=12, space_after=Pt(14))

# ── Project title ──
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(20)
r = p.add_run('AI vs Human Code Detector')
r.bold = True
r.font.name = 'Metropolis'
r.font.size = Pt(18)
r.font.color.rgb = RGBColor(26, 35, 126)  # Navy

# ── Submitted by ──
cover_line('SUBMITTED BY', bold=True, size=12, space_after=Pt(4))
cover_line('<Your Full Name>', bold=False, size=12, space_after=Pt(2))
cover_line('<University Roll Number>', bold=False, size=12, space_after=Pt(14))

# ── Guide ──
cover_line('UNDER THE GUIDANCE OF', bold=True, size=12, space_after=Pt(4))
cover_line('<Guide\'s Full Name>', bold=False, size=12, space_after=Pt(2))
cover_line('Assistant Professor', bold=False, size=12, space_after=Pt(20))

# ── Bottom divider ──
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(10)
p.add_run('─' * 65).font.size = Pt(10)

# ── Institution ──
cover_line('Department of Computer Science & Engineering, Faculty of Engineering', bold=True, size=12, space_after=Pt(2))
cover_line('MEDICAPS UNIVERSITY, INDORE – 453331', bold=True, size=12, space_after=Pt(2))
cover_line('August – December 2026', bold=False, size=12, space_after=Pt(0))

page_break()

# ─────────────────────────────────────────────────────────────────────────────
# 1. INTRODUCTION
# ─────────────────────────────────────────────────────────────────────────────
h1('1. Introduction')

para(
    'The "AI vs Human Code Detector" project is a Machine Learning-based web application designed to '
    'detect and classify the authorship of Python code snippets. As Artificial Intelligence tools such as '
    'ChatGPT (OpenAI), GitHub Copilot (Microsoft), Claude (Anthropic), and Gemini (Google) become '
    'increasingly powerful and widely adopted in software development, the ability to determine whether a '
    'given piece of code was written by a human programmer or generated by an AI model has become a '
    'critical challenge in the fields of academic integrity, software quality assurance, and intellectual '
    'property management.'
)
para(
    'According to the "State of AI vs Human Code Generation Report" (CodeRabbit, 2025), AI-generated '
    'code introduces approximately 1.7 times more defects per pull request than human-written code. '
    'Specific findings include a 3x spike in readability issues, a 75% increase in logic and correctness '
    'defects, and security vulnerabilities up to 2.74x more prevalent in AI-authored submissions. '
    'These statistics highlight a growing and urgent need for a reliable tool capable of identifying the '
    'source of code—both for quality control and safety purposes.'
)
para(
    'Existing manual methods of detecting AI-generated code are completely impractical. Modern Large '
    'Language Models (LLMs) produce syntactically correct, well-formatted, and highly readable code that '
    'closely mimics human output. Existing commercial detectors, such as GPTZero (for text), are '
    'primarily designed for natural language, not programming code, and suffer from high false-positive '
    'rates. They also fail to distinguish between specific AI models, only providing a binary '
    '"human or AI" answer rather than a detailed attribution.'
)
para(
    'To solve this problem, the proposed project applies stylometric analysis—a technique originally used '
    'in literary authorship detection—to source code. By extracting over 22 distinct stylistic features '
    '(such as comment density, type hint usage, variable name lengths, docstring frequency, nesting '
    'depth, and lambda/comprehension usage), and training a Random Forest Classifier on profiles derived '
    'from real AI and human coding patterns, the system can accurately attribute code to one of five '
    'categories: Human, ChatGPT, GitHub Copilot, Claude, or Gemini.'
)
para(
    'The expected outcomes of this project include: (1) a transparent, interpretable ML model with over '
    '90% accuracy on test data; (2) a clean, minimalist web interface with pastel color design; '
    '(3) a confidence score and feature breakdown explaining exactly why the model made its prediction; '
    'and (4) a system that is simple enough to explain and demonstrate in a viva/examination setting, '
    'using a plain Flask + Scikit-Learn + HTML/JS stack.'
)

# ─────────────────────────────────────────────────────────────────────────────
# 2. LITERATURE REVIEW
# ─────────────────────────────────────────────────────────────────────────────
h1('2. Literature Review')

para(
    'The following section reviews key research works, industry reports, and datasets that directly '
    'informed the design and approach of this project:'
)

h2('Study 1 – Cotroneo et al. (2025): Large-Scale Defect Analysis')
para(
    'A comprehensive study comparing over 500,000 human-written vs. AI-generated code samples analysed '
    'defects, vulnerabilities, and structural complexity. Key findings used in our project:'
)
bullet('AI-generated code is structurally simpler and uses more repetitive patterns (lower nesting depth).')
bullet('AI code is significantly more prone to high-risk security vulnerabilities, including command injection (CWE-78) and improper input validation (CWE-20).')
bullet('Human code contains more unused variables, complex logic, and magic numbers.')
bullet('These behavioural differences directly form the basis of our stylometric feature engineering.')

h2('Study 2 – CodeRabbit "State of AI vs Human Code Generation Report" (Dec 2025)')
para('CodeRabbit analyzed 470 open-source GitHub pull requests (320 AI-authored, 150 human-only):')
bullet('AI PRs averaged 10.83 issues per PR vs 6.45 for human PRs — a 1.7x increase.')
bullet('Readability issues were 3x more common in AI-generated code.')
bullet('Logic and correctness defects were 75% more frequent in AI PRs.')
bullet('Security vulnerabilities were up to 2.74x more common, including insecure password handling.')
bullet('Naming inconsistencies appeared nearly 2x more often in AI code.')
bullet('These statistics validated our approach: if AI has measurable stylistic defects, stylometric features can classify it.')
bullet('Reference: https://www.coderabbit.ai/blog/state-of-ai-vs-human-code-generation-report')

h2('Study 3 – ScienceDirect / Data in Brief Datasets')
para('Multiple datasets and articles from ScienceDirect (Data in Brief journal) on AI code stylometrics:')
bullet('AI models like Copilot overuse type hints and return annotations in almost every function.')
bullet('ChatGPT consistently generates detailed docstrings for every public function.')
bullet('Human code frequently uses single-letter variable names and "magic numbers" (hardcoded values).')
bullet('Claude produces verbose, explanatory inline comments, unlike human developers who comment sparingly.')
bullet('This dataset directly shaped the per-class feature profiles used in our training data generation.')

h2('Study 4 – Limitations of Existing Systems')
para('Analysis of current AI code detection tools revealed major gaps:')
bullet('Tools like GPTZero and Copyleaks are designed for natural language text, not source code.')
bullet('Deep learning-based detectors are computationally expensive and require large GPU resources.')
bullet('Existing tools act as "black boxes" — they provide no explanation for why code is flagged.')
bullet('No public tool currently identifies which specific AI model generated the code.')
bullet('Our project directly addresses all these limitations using interpretable ML and feature attribution.')

# ─────────────────────────────────────────────────────────────────────────────
# 3. PROBLEM DEFINITION
# ─────────────────────────────────────────────────────────────────────────────
h1('3. Problem Definition')

para(
    'The rapid and widespread adoption of AI coding assistants has created a critical gap in the ability '
    'of educational institutions, development teams, and organizations to verify the true authorship of '
    'source code. The specific problems that this project intends to solve are outlined below:'
)

h2('Problem 1 – Authorship Verification')
bullet('Universities and colleges cannot determine if submitted code assignments were written by students or generated by AI tools like ChatGPT or Copilot.')
bullet('Companies cannot audit whether production code was generated by AI models that may have been trained on private or copyrighted data.')
bullet('No lightweight, open-source, and explainable tool currently exists that classifies code by specific AI model.')

h2('Problem 2 – Security Risks of AI-Generated Code')
bullet('AI-generated code has been shown to introduce high-risk security vulnerabilities at a significantly higher rate than human code.')
bullet('Common AI-generated vulnerabilities include: command injection (CWE-78), insecure credential handling, SQL injection, improper exception management, and missing null checks.')
bullet('Security issues were up to 2.74x more prevalent in AI-authored code (CodeRabbit, 2025).')
bullet('Without a tool to detect AI-generated code, development teams cannot apply appropriate security audits to AI-written sections of a codebase.')

h2('Problem 3 – Data Privacy Risks')
bullet('AI coding assistants like Copilot and ChatGPT collect the code, prompts, and context that users submit to refine their training algorithms.')
bullet('When developers paste proprietary business logic, API keys, or sensitive algorithms into AI assistants, they risk exposing confidential intellectual property to third-party servers.')
bullet('Organizations may inadvertently violate GDPR, HIPAA, or NDAs by submitting sensitive code to public AI services.')
bullet('A reliable AI code detector helps organizations identify and flag which code segments were submitted to external AI services.')

h2('Problem 4 – Lack of Transparency')
bullet('Existing AI detectors do not explain their predictions — they simply output a percentage.')
bullet('This makes them useless in academic or legal contexts where a clear, explainable reason is required.')
bullet('Our project provides a feature-by-feature breakdown (e.g., "This code scored 0.92 on docstring_count, which is a strong ChatGPT indicator").')

# ─────────────────────────────────────────────────────────────────────────────
# 4. OBJECTIVES
# ─────────────────────────────────────────────────────────────────────────────
h1('4. Objectives')
para('The goals that this project intends to achieve are as follows (5–7 objectives):')
numbered('To develop a comprehensive Python-based stylometric feature extractor that mathematically captures over 22 measurable coding style traits from any given Python code snippet.')
numbered('To design and generate a high-quality, research-backed training dataset that accurately represents the unique coding patterns of Human developers, ChatGPT, GitHub Copilot, Claude, and Gemini.')
numbered('To implement a trained Random Forest / Gradient Boosting Machine Learning classifier capable of accurately categorizing the authorship of code snippets into one of five classes.')
numbered('To build a minimalist, responsive web-based User Interface (HTML + CSS + JavaScript) with a pastel colour scheme (brown, off-white) that allows any user to submit code and receive a prediction in real-time.')
numbered('To provide a fully transparent, feature-level explanation of every prediction — showing the user which stylistic features contributed most to the decision.')
numbered('To expose the ML model via a Flask REST API (POST /predict endpoint) enabling easy integration and testability.')
numbered('To analyse and visualize model performance metrics, including per-class accuracy, confusion matrix, and feature importance scores, on a dedicated "Model Statistics" page.')

# ─────────────────────────────────────────────────────────────────────────────
# 5. METHODOLOGY
# ─────────────────────────────────────────────────────────────────────────────
h1('5. Methodology')
para('The project will be developed using the following structured methodology:')

h2('A. Requirement Analysis')

para('Functional Requirements:')
bullet('The system must accept any Python code snippet as input (pasted in a text box).')
bullet('The system must extract exactly 22 stylometric features from the submitted code using a custom Python parser.')
bullet('The system must run the trained ML model on the feature vector and return a class prediction.')
bullet('The system must display a confidence score (0–100%) for the top predicted class.')
bullet('The system must display a ranked list of the top 5 features that most influenced the decision.')
bullet('The system must display a bar chart of probability scores for all 5 classes (Human, ChatGPT, Copilot, Claude, Gemini).')
bullet('The system must include a "How It Works" page explaining the feature extraction and ML process.')
bullet('The system must include a "Model Statistics" page displaying accuracy, precision, recall, F1-score, and a confusion matrix.')
bullet('The system must provide an "About" page describing the project and team.')

para('Non-Functional Requirements:')
bullet('Performance: The API must return a prediction in under 2 seconds for any input up to 500 lines of code.')
bullet('Accuracy: The model must achieve a minimum of 85% accuracy on test data across all 5 classes.')
bullet('Usability: The interface must be intuitive and usable without any training or manual.')
bullet('Portability: The system must run on any machine with Python 3.8+ and a modern web browser, with no internet connection required after initial setup.')
bullet('Maintainability: The code must be modular and well-documented so the model can be retrained easily with new data.')
bullet('Scalability: The Flask API must be designed to accept batch requests for future expansion.')
bullet('Security: No user-submitted code must be stored permanently — all analysis is stateless and in-memory.')

h2('B. System Design')
para('The system design incorporates all five core software engineering architectural views (Entity Relationship Diagram, Data Flow Diagram, Use Case Diagram, Database Design, and System Architecture) consolidated into a single unified master diagram:')

embed_image('/tmp/unified_system_diagram.jpg', width=Inches(6.0), caption_text='Fig 1 – Complete System Design (ER Diagram, DFD, Use Case Diagram, Database Design, and System Architecture)')

para('Architectural Component Descriptions:')
bullet('1. ER Diagram (Top-Left): Illustrates the conceptual entities (SourceCode, FeatureVector, and Prediction) and their relational cardinality (1:1 feature extraction and 1:N prediction evaluations) with associated attribute fields.')
bullet('2. Data Flow Diagram (DFD) (Top-Right): Delineates the two primary data flows: (A) Offline Model Training Pipeline from the CodeSearchNet dataset through preprocessing and cross-validation to model.pkl, and (B) Online Inference Flow from user submission through real-time AST feature extraction to prediction generation.')
bullet('3. Use Case Diagram (Middle-Left): Outlines end-user interactions (submitting source code, selecting language, viewing syntax-highlighted code, triggering analysis, and reviewing confidence metrics) and their inclusion of the core Code Classification Engine.')
bullet('4. Database Design (Middle-Right): Details the zero-retention, privacy-preserving in-memory architecture. Since user source code is never permanently stored on disk, the system processes payloads dynamically in volatile RAM using pre-trained serialized model weights (model.pkl).')
bullet('5. System Architecture (Bottom): Comprehensive end-to-end multi-tier pipeline showing the separation between the offline Backend Training Pipeline (Google Colab / Scikit-Learn) and the online Web Application / Inference Service (Flask REST API + HTML5/CSS/JS frontend).')

h2('C. Development – Technologies Used')
para('The project uses a deliberately simple and explainable technology stack, consisting of two main layers:')

para('Frontend (Client-Side):')
bullet('HTML5 – Structure of all web pages (index.html, detector.html, how-it-works.html, model-stats.html, about.html).')
bullet('Vanilla CSS – Custom styling using pastel colours (off-white #f8f4ef, warm brown #8b5e3c) with CSS variables for the design system. No frameworks used — all CSS is hand-written for full control.')
bullet('JavaScript (Vanilla) – Handles the API call to the Flask backend via fetch(), parses the JSON response, dynamically renders the prediction result, confidence bars, and feature breakdown onto the page without a page reload.')
bullet('Google Fonts – "Lato" and "Playfair Display" for typography to match the aesthetic theme.')

para('Backend (Server-Side):')
bullet('Python 3.10+ – Core language for all backend logic.')
bullet('Flask (v3.x) – Lightweight WSGI web framework used to build the REST API. Exposes two endpoints: GET / (health check) and POST /predict (main prediction endpoint).')
bullet('CORS (Flask-CORS) – Allows the frontend JavaScript to make cross-origin requests to the Flask backend running on port 5001.')

para('Machine Learning:')
bullet('Scikit-Learn – Used for the RandomForestClassifier and GradientBoostingClassifier, StratifiedKFold cross-validation, and CalibratedClassifierCV for calibrated probability scores.')
bullet('NumPy – Numerical operations for feature vector construction and normalization.')
bullet('Joblib – Serializes and deserializes the trained model (model.pkl) for persistence.')
bullet('Feature Extractor (feature_extractor.py) – A custom Python module using the ast (Abstract Syntax Tree) module and regex to extract all 22 stylometric features from raw code.')

para('The 22 Stylometric Features Extracted:')
bullet('avg_line_length – Average number of characters per line of code.')
bullet('comment_ratio – Proportion of lines that are block (# prefix) comments.')
bullet('inline_comment_ratio – Proportion of code lines that have inline trailing comments.')
bullet('has_docstring – Binary flag: does the snippet have at least one docstring?')
bullet('docstring_count – Total number of docstrings (triple-quoted strings) in the code.')
bullet('has_type_hints – Binary flag: does any function have parameter type annotations?')
bullet('type_hint_count – Total count of type annotations across all function parameters.')
bullet('blank_line_ratio – Proportion of lines that are completely blank.')
bullet('try_except_ratio – Proportion of lines inside try/except blocks.')
bullet('function_count – Total number of defined functions.')
bullet('avg_var_name_length – Average length of variable identifiers.')
bullet('magic_number_count – Count of hardcoded numeric literals (e.g., 42, 100, 3.14).')
bullet('max_nesting_depth – Maximum indentation depth of any block in the code.')
bullet('assert_count – Total number of assert statements.')
bullet('comprehension_count – Total number of list/dict/set comprehensions.')
bullet('lambda_count – Total number of lambda expressions.')
bullet('snake_case_ratio – Proportion of identifiers using snake_case naming.')
bullet('camel_case_ratio – Proportion of identifiers using camelCase naming.')
bullet('return_annotations – Count of functions that have return type annotations (e.g., -> int).')
bullet('print_ratio – Proportion of lines containing a print() statement.')
bullet('fstring_count – Total count of f-string literals.')
bullet('code_length_log – Natural logarithm of total code character length (for scale normalization).')

h2('D. Testing')
para('The system will be thoroughly tested using the following methods:')
bullet('Unit Testing: Each of the 22 feature extraction functions will be tested independently with handcrafted code samples to verify they return correct numerical values. Example: asserting that a 10-line snippet with 2 comment lines returns a comment_ratio of 0.2.')
bullet('Integration Testing: The Flask /predict endpoint will be tested using Python\'s requests library and via the browser developer console to verify correct JSON serialization, CORS headers, and HTTP status codes (200 OK, 400 Bad Request for empty input).')
bullet('Model Accuracy Testing: The trained ML model will be evaluated on a held-out test set (20% split) using classification_report() from Scikit-Learn, reporting Precision, Recall, F1-Score, and Accuracy for each of the 5 classes.')
bullet('System Testing: End-to-end testing by submitting real code samples (known ChatGPT outputs, real GitHub code, etc.) through the web UI and verifying the prediction matches expectation.')
bullet('User Acceptance Testing (UAT): The application will be demonstrated to peers and the guide to evaluate interface clarity, ease of use, and quality of the explanations provided.')

h2('E. Implementation')
para('The implementation plan consists of the following phases:')
bullet('Phase 1 – Feature Engineering: Writing and testing the feature_extractor.py module against diverse code samples.')
bullet('Phase 2 – Data Generation: Running train_model_final.py to generate 4,000 synthetic training vectors (800 per class) using the research-backed statistical profiles for each AI/human class.')
bullet('Phase 3 – Model Training: Training the Random Forest + GBC ensemble, applying CalibratedClassifierCV for calibrated probability output, and saving the model via joblib.')
bullet('Phase 4 – Backend API: Building the Flask app.py server with the /predict endpoint that loads the model, calls the feature extractor, and returns a structured JSON response.')
bullet('Phase 5 – Frontend UI: Building all 5 HTML pages with full CSS styling and JavaScript logic for live API interaction.')
bullet('Phase 6 – Integration & Testing: Connecting frontend to backend, verifying all edge cases (empty input, short code, syntax errors), and finalizing the deployment.')
bullet('Phase 7 – Evaluation: Running the full test suite and preparing the model statistics page.')

# ─────────────────────────────────────────────────────────────────────────────
# 6. REFERENCES
# ─────────────────────────────────────────────────────────────────────────────
h1('6. References')
numbered('[1] D. Cotroneo, C. Improta, P. Liguori, "Human-Written vs. AI-Generated Code: A Large-Scale Study of Defects, Vulnerabilities, and Complexity," IEEE/ACM, 2025.')
numbered('[2] CodeRabbit, "State of AI vs Human Code Generation Report," December 2025. [Online]. Available: https://www.coderabbit.ai/blog/state-of-ai-vs-human-code-generation-report')
numbered('[3] Various Authors, "Datasets and research articles on AI code stylometrics and authorship detection," Data in Brief, ScienceDirect, Elsevier, 2024–2025.')
numbered('[4] Scikit-Learn Development Team, "Scikit-Learn: Machine Learning in Python," v1.4+. [Online]. Available: https://scikit-learn.org/stable/')
numbered('[5] Pallets Projects, "Flask – A lightweight WSGI web application framework," v3.x. [Online]. Available: https://flask.palletsprojects.com/')
numbered('[6] Python Software Foundation, "ast – Abstract Syntax Trees," Python 3.x Standard Library. Available: https://docs.python.org/3/library/ast.html')
numbered('[7] GitHub, "GitHub Copilot – AI pair programmer," Microsoft Corporation. [Online]. Available: https://github.com/features/copilot')
numbered('[8] MITRE Corporation, "Common Weakness Enumeration (CWE) – Software Security Flaw Taxonomy." [Online]. Available: https://cwe.mitre.org/')

# ─────────────────────────────────────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────────────────────────────────────
out_path = '/Users/notyashxd/Documents/AI_vs_Human_Code_Detector_Synopsis_Final.docx'
doc.save(out_path)
print(f'SUCCESS – Saved to: {out_path}')
