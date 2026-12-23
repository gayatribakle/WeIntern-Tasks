"""Generate diverse sample resumes in both PDF and TXT formats."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT_DIR = Path(__file__).resolve().parent.parent
RESUMES_DIR = ROOT_DIR / "samples" / "resumes"


def _write_pdf_resume(output_path: Path, lines: List[Tuple[str, str]], accent_hex: str = "#1E3A8A") -> None:
    """Create a realistic PDF resume from (style_tag, text) pairs."""
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    name_style = ParagraphStyle(
        "Name", parent=styles["Heading1"], fontSize=17, textColor=colors.HexColor("#0F172A"), spaceAfter=2
    )
    contact_style = ParagraphStyle(
        "Contact", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=10
    )
    heading_style = ParagraphStyle(
        "Heading",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor(accent_hex),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9.8, leading=13.5, textColor=colors.HexColor("#1E293B"), spaceAfter=2
    )

    style_map = {
        "name": name_style,
        "contact": contact_style,
        "heading": heading_style,
        "body": body_style,
    }

    story = []
    for tag, text in lines:
        if tag == "spacer":
            story.append(Spacer(1, 6))
        else:
            story.append(Paragraph(text, style_map[tag]))
    doc.build(story)


def generate_all_samples() -> None:
    RESUMES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Priya Sharma - PDF (Strong Fit for ML/NLP Engineer)
    _write_pdf_resume(
        RESUMES_DIR / "priya_sharma_ml_engineer.pdf",
        [
            ("name", "Priya Sharma"),
            ("contact", "priya.sharma@email.com | +1-415-555-0192 | linkedin.com/in/priyasharma-ml | github.com/priyasharma"),
            ("heading", "PROFESSIONAL SUMMARY"),
            ("body", "Senior Machine Learning and NLP Engineer with 6+ years of experience building production text classification, semantic search, TF-IDF ranking, and RAG systems in Python."),
            ("heading", "TECHNICAL SKILLS"),
            ("body", "Languages: Python, SQL, Bash | ML &amp; NLP: Scikit-learn, PyTorch, TensorFlow, NLTK, spaCy, HuggingFace Transformers, Sentence-BERT, Large Language Models, RAG, TF-IDF, Pandas, NumPy | Engineering: FastAPI, Flask, Docker, Kubernetes, AWS, PostgreSQL, Git, CI/CD, Pytest, Streamlit, Airflow"),
            ("heading", "WORK EXPERIENCE"),
            ("body", "<b>Lead NLP Engineer — Vectra AI Labs</b> (Jan 2022 - Present)"),
            ("body", "• Architected a high-throughput document screening and cosine similarity ranking engine using Python, Scikit-learn, spaCy, and HuggingFace Transformers, reducing recruiter triage time by 64%."),
            ("body", "• Deployed FastAPI microservices on AWS EKS using Docker, Kubernetes, and GitHub Actions CI/CD."),
            ("body", "<b>Machine Learning Engineer — CloudPulse Analytics</b> (Mar 2019 - Dec 2021)"),
            ("body", "• Built customer intent models using PyTorch, NLTK, and PostgreSQL feature stores; created internal Streamlit evaluation tools."),
            ("heading", "EDUCATION"),
            ("body", "M.S. in Computer Science (Machine Learning Track), Georgia Institute of Technology — 2019"),
            ("body", "B.Tech in Computer Science &amp; Engineering, NIT Trichy — 2017"),
        ],
        accent_hex="#1E3A8A",
    )

    # 2. Marcus Chen - TXT (Good Fit for ML/NLP, strong Python/backend, less NLP depth)
    (RESUMES_DIR / "marcus_chen_python_backend.txt").write_text(
        """Marcus Chen
marcus.chen@email.com | (206) 555-0148 | github.com/marcuschen

SUMMARY
Backend & Machine Learning Systems Engineer with 4.5 years of experience building scalable APIs and data pipelines in Python and AWS.

CORE COMPETENCIES
- Languages: Python, SQL, Go
- Frameworks & Tools: FastAPI, Flask, Django, Docker, Kubernetes, AWS, PostgreSQL, Redis, Git, CI/CD, Pytest
- Data & ML: Scikit-learn, Pandas, NumPy, XGBoost, Natural Language Processing, TF-IDF, Airflow

EXPERIENCE
Senior Python Engineer | FinStream Technologies | May 2021 - Present
- Built low-latency scoring APIs using FastAPI, PostgreSQL, and Docker deployed on AWS ECS.
- Implemented automated ETL pipelines with Airflow and Scikit-learn risk models with 95% Pytest coverage.

Software Engineer | DataForge Systems | Jun 2019 - Apr 2021
- Developed Flask REST APIs and SQL reporting services; automated CI/CD releases via GitHub Actions.

EDUCATION
B.S. in Computer Science, University of Washington (2019)
""",
        encoding="utf-8",
    )

    # 3. Elena Rostova - PDF (Data Analyst / BI Specialist)
    _write_pdf_resume(
        RESUMES_DIR / "elena_rostova_data_analyst.pdf",
        [
            ("name", "Elena Rostova"),
            ("contact", "elena.rostova@email.com | +1-312-555-0174 | linkedin.com/in/elenarostova"),
            ("heading", "PROFILE"),
            ("body", "Detail-oriented Data Analyst with 4 years of experience in SQL analytics, A/B testing, statistical modeling, and executive BI dashboards."),
            ("heading", "SKILLS"),
            ("body", "SQL, PostgreSQL, BigQuery, Snowflake, Python, Pandas, NumPy, Matplotlib, Seaborn, Tableau, Power BI, Excel, A/B Testing, Statistical Modeling, ETL, Git"),
            ("heading", "EXPERIENCE"),
            ("body", "<b>Senior Product Data Analyst — ShopMetric Corp</b> (Feb 2022 - Present)"),
            ("body", "• Designed A/B Testing frameworks and cohort retention models using Python (Pandas, NumPy, Seaborn) and BigQuery SQL."),
            ("body", "• Built executive KPI dashboards in Tableau and Power BI, streamlining weekly leadership reporting."),
            ("body", "<b>Business Intelligence Analyst — NorthStar Retail</b> (Jul 2020 - Jan 2022)"),
            ("body", "• Automated ETL data pipelines into PostgreSQL and built forecasting models in Excel and Python."),
            ("heading", "EDUCATION"),
            ("body", "B.S. in Applied Statistics, University of Illinois Urbana-Champaign — 2020"),
        ],
        accent_hex="#0F766E",
    )

    # 4. Devon Brooks - PDF (Full-Stack Developer — Low fit for ML, Strong Fit for Full-Stack JD)
    _write_pdf_resume(
        RESUMES_DIR / "devon_brooks_fullstack.pdf",
        [
            ("name", "Devon Brooks"),
            ("contact", "devon.brooks@email.com | +1-646-555-0131 | github.com/devonbrooks"),
            ("heading", "CAREER SUMMARY"),
            ("body", "Full-Stack Software Engineer with 5 years of experience shipping high-traffic SaaS products using React, Next.js, TypeScript, and Node.js."),
            ("heading", "TECH STACK"),
            ("body", "TypeScript, JavaScript, React, Next.js, Node.js, Express.js, Tailwind CSS, HTML, CSS, GraphQL, REST API, PostgreSQL, Redis, Docker, AWS, Git, GitHub Actions, CI/CD"),
            ("heading", "EMPLOYMENT HISTORY"),
            ("body", "<b>Senior Full-Stack Engineer — BrightBoard SaaS</b> (Apr 2021 - Present)"),
            ("body", "• Led frontend and backend architecture using Next.js, React, TypeScript, Node.js, and PostgreSQL with Redis caching."),
            ("body", "• Containerized services with Docker and automated deployments on AWS using GitHub Actions CI/CD."),
            ("body", "<b>Frontend Software Engineer — PixelCraft Studio</b> (Jan 2019 - Mar 2021)"),
            ("body", "• Built responsive web interfaces in React, TypeScript, GraphQL, and Tailwind CSS."),
            ("heading", "EDUCATION"),
            ("body", "B.S. in Software Engineering, Rochester Institute of Technology — 2018"),
        ],
        accent_hex="#7C3AED",
    )

    # 5. Aarav Patel - TXT (Junior / Entry-Level ML Candidate)
    (RESUMES_DIR / "aarav_patel_junior_ds.txt").write_text(
        """Aarav Patel
aarav.patel@email.com | +91-98765-43210 | linkedin.com/in/aaravpatel-ds

OBJECTIVE
Recent Computer Science graduate with 1 year of internship and academic project experience in Machine Learning, Python, and NLP.

TECHNICAL SKILLS
Python, C++, SQL, Scikit-learn, Pandas, NumPy, Matplotlib, NLTK, TensorFlow, Flask, Git, Streamlit

EXPERIENCE
Data Science Intern | NovaTech Solutions | Jun 2024 - Dec 2024
- Built a prototype FAQ classifier using NLTK preprocessing, TF-IDF vectorization, and Scikit-learn logistic regression.
- Visualized exploratory findings with Pandas and Matplotlib inside a Streamlit demo app.

PROJECTS
- Resume Keyword Matcher: Extracted skills from text resumes and computed cosine similarity scores in Python.

EDUCATION
B.Tech in Computer Science, Vellore Institute of Technology (2024)
""",
        encoding="utf-8",
    )

    print(f"Generated 5 sample resumes in {RESUMES_DIR}")


if __name__ == "__main__":
    generate_all_samples()
