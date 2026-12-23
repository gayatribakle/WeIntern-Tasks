# Resume Screening AI

An AI-powered resume screening and candidate ranking system that parses PDF and plain-text resumes, extracts structured sections (skills, education, experience, contact metadata), computes TF-IDF cosine similarity and skill-coverage scores against any job description, and produces ranked leaderboards and exportable candidate reports (CSV, PDF, Markdown, JSON).

---

## Key Features

- **Multi-Format Resume Ingestion**: Supports `.pdf` (via `pdfplumber` with automatic `PyPDF2` fallback) and `.txt` / `.md` resumes (UTF-8, CP1252, Latin-1 encoding fallback).
- **Structured Section Parsing**: Automatically segments resumes into Header, Summary, Skills, Experience, Education, Projects, and Certifications across varied formatting styles.
- **NLP Preprocessing & NER**: Applies tokenization, stop-word removal, and WordNet lemmatization (`NLTK`), plus optional named-entity recognition (`spaCy` `en_core_web_sm`) for candidate/organization detection.
- **Domain Skill Extraction**: Boundary-aware regex matcher across 80+ canonical tech/data/cloud/BI skills and aliases (handles edge cases like `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, `Scikit-learn`, `Kubernetes`/`k8s`, and prevents single-letter false positives like `Go`, `C`, `R`).
- **Explainable Scoring & Ranking**: Combines TF-IDF cosine similarity, job-skill coverage, and experience alignment into a normalized `0–100%` score with configurable weights and fit tiers.
- **Interactive UI & CLI**: Includes both a **Streamlit** web dashboard (`app.py`) and a **CLI** (`cli.py`) for batch screening and report export.

---

## Project Structure

```text
.
├── app.py                          # Streamlit web UI
├── cli.py                          # Command-line screening & report generator
├── pyproject.toml                  # Pytest configuration
├── requirements.txt                # Python dependencies
├── README.md                       # Documentation & scoring algorithm explanation
├── src/
│   ├── __init__.py
│   ├── skills_taxonomy.py          # Canonical domain skills, categories, and aliases
│   ├── parser.py                   # PDF/text extraction, section splitter, experience parser
│   ├── nlp_processor.py            # NLTK preprocessing, lemmatization, skill & NER extraction
│   ├── scorer.py                   # TF-IDF cosine similarity, composite scoring, ranking
│   └── reporter.py                 # CSV, JSON, Markdown, and PDF report exporters
├── scripts/
│   └── generate_samples.py         # Generates sample PDF & TXT resumes
├── samples/
│   ├── job_descriptions/           # Sample job descriptions (.txt)
│   └── resumes/                    # Sample candidate resumes (.pdf and .txt)
├── reports/                        # Generated sample ranking reports (CSV, PDF, MD, JSON)
└── tests/
    └── test_screening.py           # Automated pytest test suite
```

---

## Installation & Setup

1. **Install dependencies** (Python 3.9+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Optional spaCy English model** (for NER assistance):
   ```bash
   python -m spacy download en_core_web_sm
   ```
   *(NLTK corpora `punkt`, `punkt_tab`, `stopwords`, and `wordnet` are checked and downloaded automatically on first run, with offline fallbacks.)*

---

## Usage

### 1. Streamlit Web Application
```bash
streamlit run app.py
```
From the web interface you can:
- Select a preset Job Description or paste a custom JD.
- Upload multiple `.pdf`, `.txt`, or `.md` resumes (or test directly with the built-in sample resumes).
- Adjust scoring weights (`TF-IDF`, `Skill Coverage`, `Experience`) in real time.
- Inspect the ranked leaderboard, score comparison bar chart, and per-candidate summary cards.
- Download **CSV**, **PDF**, **Markdown**, or **JSON** ranking reports.

### 2. Command-Line Interface (CLI)
```bash
python cli.py \
  --jd samples/job_descriptions/ml_engineer.txt \
  --resumes samples/resumes \
  --out-csv reports/candidate_ranking_report.csv \
  --out-pdf reports/candidate_ranking_report.pdf \
  --out-md reports/candidate_ranking_report.md \
  --out-json reports/candidate_ranking_report.json
```

### 3. Regenerate Sample Resumes & Run Tests
```bash
python scripts/generate_samples.py
pytest -v
```

---

## Scoring Algorithm Explained

The ranking engine evaluates each candidate using an explainable **3-signal composite model**:

### Step 1: Text Extraction & NLP Preprocessing
1. Raw text is extracted from PDF (`pdfplumber` -> `PyPDF2` fallback) or plain text files.
2. Text is normalized (special tokens such as `C++`, `C#`, and `.NET` are preserved as `cplusplus`, `csharp`, `dotnet`).
3. Tokens are extracted via `nltk.word_tokenize`, English stop words are removed, and remaining tokens are lemmatized via `WordNetLemmatizer` (verb + noun passes).

### Step 2: TF-IDF Cosine Similarity ($S_{\text{tfidf}}$)
Both the preprocessed job description $d_{\text{jd}}$ and all preprocessed resumes $d_1, \dots, d_n$ are vectorized into a shared unigram + bigram TF-IDF space (`ngram_range=(1, 2)`, `sublinear_tf=True`):

$$\text{TF-IDF}(t, d) = (1 + \log \text{tf}_{t,d}) \cdot \log\left(\frac{1 + N}{1 + \text{df}_t}\right)$$

Relevance between the job description vector $\mathbf{v}_{\text{jd}}$ and candidate resume vector $\mathbf{v}_i$ is computed via cosine similarity:

$$S_{\text{tfidf}}(i) = \frac{\mathbf{v}_{\text{jd}} \cdot \mathbf{v}_i}{\|\mathbf{v}_{\text{jd}}\| \, \|\mathbf{v}_i\|} \in [0, 1]$$

*(When `--semantic` / Sentence-BERT is enabled and `all-MiniLM-L6-v2` is locally cached, semantic cosine similarity is blended 50/50 with $S_{\text{tfidf}}$.)*

### Step 3: Skill Coverage Score ($S_{\text{skill}}$)
Canonical skills are extracted from both the job description ($K_{\text{jd}}$) and candidate resume ($K_i$) using alias-normalized taxonomy matching:

$$S_{\text{skill}}(i) = \frac{|K_i \cap K_{\text{jd}}|}{|K_{\text{jd}}|} \in [0, 1]$$

This directly surfaces **Matched Skills** and **Missing Skills (gaps)** in every candidate report.

### Step 4: Experience Alignment Score ($S_{\text{exp}}$)
Candidate years of experience $Y_i$ are estimated by merging non-overlapping employment date ranges (e.g., `Jan 2022 - Present`) and explicit duration statements (e.g., `6+ years of experience`). Compared against the JD target $Y_{\text{jd}}$ and modulated by domain skill relevance ($0.25 + 0.75 \cdot S_{\text{skill}}$) so unrelated tenure does not dominate:

$$S_{\text{exp}}(i) = \left(0.25 + 0.75 \cdot S_{\text{skill}}(i)\right) \times \begin{cases} \min\left(\frac{Y_i}{Y_{\text{jd}}}, 1.0\right) & \text{if } Y_{\text{jd}} > 0 \\ \min\left(\frac{Y_i}{3.0}, 1.0\right) & \text{otherwise} \end{cases}$$

### Step 5: Composite Match Score & Fit Tiers
The final percentage score combines all three normalized components (default weights $w_1 = 0.35$, $w_2 = 0.50$, $w_3 = 0.15$; if the JD specifies no required years, $w_3$ is redistributed proportionally to $w_1$ and $w_2$):

$$\text{Score}_i = 100 \times \left(w_1 S_{\text{tfidf}}(i) + w_2 S_{\text{skill}}(i) + w_3 S_{\text{exp}}(i)\right)$$

Candidates are sorted in descending order of `Score` (tie-breaking by skill score, TF-IDF score, and years of experience) and assigned a fit tier:
- **Strong Fit**: $\ge 68\%$
- **Good Fit**: $48\% – 67.9\%$
- **Moderate Fit**: $28\% – 47.9\%$
- **Low Fit**: $< 28\%$
