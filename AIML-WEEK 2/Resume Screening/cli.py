"""Command-Line Interface (CLI) for Resume Screening AI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from src.parser import ParsedResume, parse_resume
from src.reporter import (
    export_csv,
    export_json,
    export_markdown_report,
    export_pdf_report,
)
from src.scorer import ScoringWeights, screen_resumes


def collect_resume_paths(inputs: List[str]) -> List[Path]:
    """Collect all .pdf, .txt, and .md resume paths from files or directories."""
    paths: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in {".pdf", ".txt", ".md"}:
                    paths.append(child)
        elif p.is_file():
            paths.append(p)
        else:
            print(f"[WARN] Resume path not found: {item}", file=sys.stderr)
    return paths


def print_terminal_report(results, jd_profile) -> None:
    """Print a clean formatted ranking table and candidate summaries to stdout."""
    print("\n" + "=" * 86)
    print("RESUME SCREENING AI - CANDIDATE RANKING REPORT")
    print("=" * 86)
    print(f"JD Skills Detected ({len(jd_profile.required_skills)}): {', '.join(jd_profile.required_skills) or 'None'}")
    if jd_profile.required_years:
        print(f"Target Experience     : {jd_profile.required_years:.1f}+ years")
    print("-" * 86)
    header = f"{'Rank':<5} {'Candidate':<24} {'Overall':>8} {'TF-IDF':>8} {'Skills':>8} {'Exp':>7}  {'Fit Tier':<13}"
    print(header)
    print("-" * 86)
    for c in results:
        name = (c.candidate_name[:22] + "..") if len(c.candidate_name) > 24 else c.candidate_name
        print(
            f"{c.rank:<5} {name:<24} {c.overall_score:>7.1f}% {c.tfidf_score:>7.1f}% "
            f"{c.skill_score:>7.1f}% {c.years_of_experience:>5.1f}y  {c.fit_tier:<13}"
        )
    print("=" * 86)
    print("\nCANDIDATE SUMMARY REPORTS:")
    for c in results:
        print(f"\n[#{c.rank}] {c.candidate_name} ({c.filename} | {c.extraction_method})")
        print(f"  Overall Match : {c.overall_score:.1f}% ({c.fit_tier})")
        print(f"  Matched Skills: {', '.join(c.matched_skills) or 'None'}")
        print(f"  Missing Skills: {', '.join(c.missing_skills) or 'None'}")
        print(f"  Education     : {c.education_summary}")
        print(f"  Summary       : {c.summary_report}")
    print()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse resumes (PDF/TXT), extract skills, and rank candidates against a job description."
    )
    jd_group = parser.add_mutually_exclusive_group(required=True)
    jd_group.add_argument("--jd", type=str, help="Path to job description .txt/.md file")
    jd_group.add_argument("--jd-text", type=str, help="Inline job description text")

    parser.add_argument(
        "--resumes",
        nargs="+",
        required=True,
        help="One or more resume files or directories containing PDF/TXT resumes",
    )
    parser.add_argument("--out-csv", type=str, default=None, help="Output CSV report path")
    parser.add_argument("--out-pdf", type=str, default=None, help="Output PDF report path")
    parser.add_argument("--out-json", type=str, default=None, help="Output JSON report path")
    parser.add_argument("--out-md", type=str, default=None, help="Output Markdown report path")
    parser.add_argument("--w-tfidf", type=float, default=0.35, help="Weight for TF-IDF similarity (default: 0.35)")
    parser.add_argument("--w-skill", type=float, default=0.50, help="Weight for skill coverage (default: 0.50)")
    parser.add_argument("--w-exp", type=float, default=0.15, help="Weight for experience alignment (default: 0.15)")
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Blend Sentence-BERT similarity if locally cached",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.jd:
        jd_path = Path(args.jd)
        if not jd_path.is_file():
            print(f"[ERROR] Job description file not found: {jd_path}", file=sys.stderr)
            return 1
        jd_text = jd_path.read_text(encoding="utf-8")
    else:
        jd_text = args.jd_text

    resume_paths = collect_resume_paths(args.resumes)
    if not resume_paths:
        print("[ERROR] No valid PDF or text resumes found.", file=sys.stderr)
        return 1

    parsed_resumes: List[ParsedResume] = []
    for path in resume_paths:
        try:
            parsed_resumes.append(parse_resume(path))
        except Exception as exc:
            print(f"[WARN] Failed to parse {path.name}: {exc}", file=sys.stderr)

    if not parsed_resumes:
        print("[ERROR] All resume inputs failed to parse.", file=sys.stderr)
        return 1

    weights = ScoringWeights(
        tfidf_weight=args.w_tfidf,
        skill_weight=args.w_skill,
        experience_weight=args.w_exp,
    )
    jd_profile, results = screen_resumes(
        parsed_resumes,
        jd_text=jd_text,
        weights=weights,
        use_semantic_embeddings=args.semantic,
    )

    print_terminal_report(results, jd_profile)

    if args.out_csv:
        export_csv(results, args.out_csv)
        print(f"Saved CSV report      -> {args.out_csv}")
    if args.out_pdf:
        export_pdf_report(results, jd_profile, args.out_pdf)
        print(f"Saved PDF report      -> {args.out_pdf}")
    if args.out_json:
        export_json(results, jd_profile, args.out_json)
        print(f"Saved JSON report     -> {args.out_json}")
    if args.out_md:
        export_markdown_report(results, jd_profile, args.out_md)
        print(f"Saved Markdown report -> {args.out_md}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
