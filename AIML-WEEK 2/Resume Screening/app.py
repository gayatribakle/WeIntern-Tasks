"""Streamlit Web UI for Resume Screening AI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.parser import ParsedResume, parse_resume
from src.reporter import (
    export_csv,
    export_json,
    export_markdown_report,
    export_pdf_report,
    results_to_dataframe,
)
from src.scorer import ScoringWeights, analyze_job_description, screen_resumes

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_RESUMES_DIR = BASE_DIR / "samples" / "resumes"
SAMPLE_JDS_DIR = BASE_DIR / "samples" / "job_descriptions"


def _load_sample_jds() -> Dict[str, str]:
    jds: Dict[str, str] = {}
    if SAMPLE_JDS_DIR.exists():
        for path in sorted(SAMPLE_JDS_DIR.glob("*.txt")):
            label = path.stem.replace("_", " ").title()
            jds[label] = path.read_text(encoding="utf-8")
    return jds


def _load_sample_resumes() -> List[ParsedResume]:
    parsed: List[ParsedResume] = []
    if SAMPLE_RESUMES_DIR.exists():
        for path in sorted(SAMPLE_RESUMES_DIR.iterdir()):
            if path.suffix.lower() in {".pdf", ".txt", ".md"}:
                parsed.append(parse_resume(path))
    return parsed


def _tier_badge(tier: str) -> str:
    palette = {
        "Strong Fit": "🟢 Strong Fit",
        "Good Fit": "🔵 Good Fit",
        "Moderate Fit": "🟡 Moderate Fit",
        "Low Fit": "🔴 Low Fit",
    }
    return palette.get(tier, tier)


def main() -> None:
    st.set_page_config(
        page_title="Resume Screening AI",
        page_icon="📄",
        layout="wide",
    )

    st.title("Resume Screening AI")
    st.caption(
        "Automated PDF & text resume parsing, NLP skill extraction, TF-IDF cosine similarity ranking, and candidate summary reporting."
    )

    sample_jds = _load_sample_jds()

    with st.sidebar:
        st.header("Configuration")

        jd_options = ["Custom Job Description"] + list(sample_jds.keys())
        default_idx = 1 if len(jd_options) > 1 else 0
        selected_jd_preset = st.selectbox("Job Description Preset", jd_options, index=default_idx)

        st.subheader("Scoring Weights")
        w_tfidf = st.slider("TF-IDF Text Similarity", 0.0, 1.0, 0.35, 0.05)
        w_skill = st.slider("Skill Overlap Coverage", 0.0, 1.0, 0.50, 0.05)
        w_exp = st.slider("Experience Alignment", 0.0, 1.0, 0.15, 0.05)

        weights = ScoringWeights(
            tfidf_weight=w_tfidf,
            skill_weight=w_skill,
            experience_weight=w_exp,
        )
        nt, ns, ne = weights.normalized(has_required_years=True)
        st.caption(f"Normalized weights: TF-IDF {nt:.0%} | Skills {ns:.0%} | Exp {ne:.0%}")

        use_semantic = st.checkbox(
            "Use Sentence-BERT embeddings (if locally cached)",
            value=False,
            help="Blends local all-MiniLM-L6-v2 cosine similarity with TF-IDF when available.",
        )

    col_jd, col_upload = st.columns([1.25, 1])

    with col_jd:
        st.subheader("1. Job Description")
        initial_jd = sample_jds.get(selected_jd_preset, "")
        jd_text = st.text_area(
            "Paste or edit the target Job Description",
            value=initial_jd,
            height=240,
            placeholder="Paste job responsibilities, required skills, and years of experience...",
        )
        if jd_text.strip():
            jd_preview = analyze_job_description(jd_text)
            skills_preview = ", ".join(jd_preview.required_skills) if jd_preview.required_skills else "None detected"
            exp_preview = (
                f"{jd_preview.required_years:.1f}+ years"
                if jd_preview.required_years
                else "Not specified"
            )
            st.info(f"**Detected JD Skills ({len(jd_preview.required_skills)}):** {skills_preview}\n\n**Target Experience:** {exp_preview}")

    with col_upload:
        st.subheader("2. Upload Resumes (PDF / TXT)")
        uploaded_files = st.file_uploader(
            "Upload one or more candidate resumes",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        use_samples = st.checkbox(
            "Include built-in sample resumes when no files are uploaded",
            value=True,
        )

        if uploaded_files:
            st.success(f"{len(uploaded_files)} resume file(s) ready for screening.")
        elif use_samples and SAMPLE_RESUMES_DIR.exists():
            sample_count = len(list(SAMPLE_RESUMES_DIR.glob("*")))
            st.caption(f"Ready to screen {sample_count} sample resumes from `samples/resumes/`.")

    run_clicked = st.button("Screen & Rank Candidates", type="primary", use_container_width=True)

    if run_clicked:
        if not jd_text.strip():
            st.error("Please enter a Job Description before screening.")
            return

        parsed_resumes: List[ParsedResume] = []
        if uploaded_files:
            for uf in uploaded_files:
                try:
                    parsed_resumes.append(parse_resume(uf, filename=uf.name))
                except Exception as exc:
                    st.warning(f"Could not parse `{uf.name}`: {exc}")
        elif use_samples:
            parsed_resumes = _load_sample_resumes()

        if not parsed_resumes:
            st.warning("No valid resumes available to screen. Upload PDF/TXT resumes or enable sample resumes.")
            return

        jd_profile, results = screen_resumes(
            parsed_resumes,
            jd_text=jd_text,
            weights=weights,
            use_semantic_embeddings=use_semantic,
        )
        st.session_state["screening_jd_profile"] = jd_profile
        st.session_state["screening_results"] = results

    if "screening_results" in st.session_state:
        results = st.session_state["screening_results"]
        jd_profile = st.session_state["screening_jd_profile"]

        st.divider()
        st.subheader("3. Screening Results & Candidate Leaderboard")

        top_cand = results[0]
        qualified_count = sum(1 for c in results if c.overall_score >= 48.0)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Candidates Screened", len(results))
        m2.metric("Top Candidate", top_cand.candidate_name, f"{top_cand.overall_score:.1f}%")
        m3.metric("Strong / Good Fits", qualified_count)
        m4.metric("JD Skills Tracked", len(jd_profile.required_skills))

        df = results_to_dataframe(results)
        display_cols = [
            "Rank",
            "Candidate Name",
            "Fit Tier",
            "Overall Score (%)",
            "TF-IDF Similarity (%)",
            "Skill Match (%)",
            "Years Exp",
            "Matched Skills",
            "Missing Skills",
            "File",
        ]
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame(
            {
                "Candidate": [f"#{c.rank} {c.candidate_name}" for c in results],
                "Overall Score": [c.overall_score for c in results],
                "TF-IDF Similarity": [c.tfidf_score for c in results],
                "Skill Match": [c.skill_score for c in results],
            }
        ).set_index("Candidate")
        st.bar_chart(chart_df)

        st.subheader("4. Candidate Summary Reports")
        for c in results:
            with st.expander(
                f"#{c.rank} {c.candidate_name} — {c.overall_score:.1f}% ({_tier_badge(c.fit_tier)})",
                expanded=(c.rank <= 2),
            ):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Overall Match", f"{c.overall_score:.1f}%")
                c2.metric("TF-IDF Similarity", f"{c.tfidf_score:.1f}%")
                c3.metric("Skill Coverage", f"{c.skill_score:.1f}%")
                c4.metric("Experience", f"{c.years_of_experience:.1f} yrs")

                contact_bits = [bit for bit in [c.email, c.phone, *c.links] if bit]
                st.write(f"**File:** `{c.filename}` (`{c.extraction_method}`) | **Contact:** {' | '.join(contact_bits) if contact_bits else 'N/A'}")
                st.write(f"**Matched Skills ({len(c.matched_skills)}):** {', '.join(c.matched_skills) if c.matched_skills else 'None'}")
                st.write(f"**Missing JD Skills ({len(c.missing_skills)}):** {', '.join(c.missing_skills) if c.missing_skills else 'None'}")
                if c.extra_skills:
                    st.write(f"**Additional Skills:** {', '.join(c.extra_skills[:10])}")
                st.write(f"**Education:** {c.education_summary}")
                st.write(f"**Experience Highlights:** {c.experience_summary}")
                st.info(c.summary_report)

        st.subheader("5. Export Ranking Reports")
        dl1, dl2, dl3, dl4 = st.columns(4)
        dl1.download_button(
            "Download CSV Report",
            data=export_csv(results),
            file_name="candidate_ranking_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl2.download_button(
            "Download PDF Report",
            data=export_pdf_report(results, jd_profile),
            file_name="candidate_ranking_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        dl3.download_button(
            "Download Markdown Report",
            data=export_markdown_report(results, jd_profile),
            file_name="candidate_ranking_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        dl4.download_button(
            "Download JSON Report",
            data=export_json(results, jd_profile),
            file_name="candidate_ranking_report.json",
            mime="application/json",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
