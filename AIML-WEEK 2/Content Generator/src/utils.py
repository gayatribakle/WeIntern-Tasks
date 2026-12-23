"""Validation, text statistics, and helper utilities."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Optional

from src.prompts import CONTENT_TYPES, LENGTH_OPTIONS, TONE_GUIDES


class ValidationError(ValueError):
    """Raised when user inputs fail validation rules."""


@dataclass(frozen=True)
class ContentMetrics:
    """Word, character, sentence, paragraph, and reading-time statistics."""

    word_count: int
    char_count: int
    char_count_no_spaces: int
    sentence_count: int
    paragraph_count: int
    reading_time_seconds: int
    reading_time_label: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "word_count": self.word_count,
            "char_count": self.char_count,
            "char_count_no_spaces": self.char_count_no_spaces,
            "sentence_count": self.sentence_count,
            "paragraph_count": self.paragraph_count,
            "reading_time_seconds": self.reading_time_seconds,
            "reading_time_label": self.reading_time_label,
        }


def compute_content_metrics(text: str) -> ContentMetrics:
    """Compute word count, character counts, paragraphs, and estimated reading time."""
    if not text or not text.strip():
        return ContentMetrics(
            word_count=0,
            char_count=len(text or ""),
            char_count_no_spaces=len((text or "").replace(" ", "").replace("\n", "").replace("\t", "")),
            sentence_count=0,
            paragraph_count=0,
            reading_time_seconds=0,
            reading_time_label="0 sec read",
        )

    words = re.findall(r"\b[\w'-]+\b", text)
    word_count = len(words)
    char_count = len(text)
    char_count_no_spaces = len(re.sub(r"\s+", "", text))

    # Split non-empty paragraphs separated by blank lines or single newlines for social posts
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    sentences = [s for s in re.split(r"[.!?]+(?:\s|$)", text.strip()) if s.strip()]

    # Average reading speed ~200 words per minute (~3.33 wps)
    seconds = max(5, int(math.ceil((word_count / 200.0) * 60))) if word_count > 0 else 0
    if seconds < 60:
        reading_label = f"{seconds} sec read"
    else:
        mins = max(1, round(seconds / 60))
        reading_label = f"{mins} min read"

    return ContentMetrics(
        word_count=word_count,
        char_count=char_count,
        char_count_no_spaces=char_count_no_spaces,
        sentence_count=len(sentences),
        paragraph_count=len(paragraphs),
        reading_time_seconds=seconds,
        reading_time_label=reading_label,
    )


def validate_generation_request(payload: Dict[str, object]) -> Dict[str, str]:
    """Validate and normalize a content generation request payload."""
    if not isinstance(payload, dict):
        raise ValidationError("Request payload must be a JSON object.")

    topic = str(payload.get("topic") or "").strip()
    if not topic:
        raise ValidationError("Please enter a topic or prompt before generating content.")
    if len(topic) < 3:
        raise ValidationError("Topic must be at least 3 characters long for coherent generation.")
    if len(topic) > 6000:
        raise ValidationError("Topic input exceeds the 6,000-character limit.")

    content_type = str(payload.get("content_type") or "blog_post").strip()
    if content_type not in CONTENT_TYPES:
        allowed = ", ".join(CONTENT_TYPES.keys())
        raise ValidationError(f"Unsupported content type '{content_type}'. Choose one of: {allowed}.")

    tone = str(payload.get("tone") or "professional").strip()
    if tone not in TONE_GUIDES:
        allowed = ", ".join(TONE_GUIDES.keys())
        raise ValidationError(f"Unsupported tone '{tone}'. Choose one of: {allowed}.")

    length = str(payload.get("length") or "medium").strip()
    if length not in LENGTH_OPTIONS:
        raise ValidationError("Length must be one of: short, medium, long.")

    audience = str(payload.get("audience") or "").strip()
    keywords = str(payload.get("keywords") or "").strip()
    provider = str(payload.get("provider") or "auto").strip().lower()
    model = str(payload.get("model") or "").strip()
    api_key = str(payload.get("api_key") or "").strip()

    if len(audience) > 200:
        raise ValidationError("Target audience description must be 200 characters or fewer.")
    if len(keywords) > 300:
        raise ValidationError("Keywords field must be 300 characters or fewer.")

    return {
        "topic": topic,
        "content_type": content_type,
        "tone": tone,
        "length": length,
        "audience": audience,
        "keywords": keywords,
        "provider": provider,
        "model": model,
        "api_key": api_key,
    }


def validate_refinement_request(payload: Dict[str, object]) -> Dict[str, str]:
    """Validate and normalize a content refinement request payload."""
    if not isinstance(payload, dict):
        raise ValidationError("Request payload must be a JSON object.")

    previous_content = str(payload.get("previous_content") or "").strip()
    if not previous_content:
        raise ValidationError("Generate content first before requesting a refinement.")

    instruction = str(payload.get("instruction") or "").strip()
    if not instruction:
        raise ValidationError("Please select or type a refinement instruction.")
    if len(instruction) > 1000:
        raise ValidationError("Refinement instruction must be 1,000 characters or fewer.")

    content_type = str(payload.get("content_type") or "blog_post").strip()
    if content_type not in CONTENT_TYPES:
        raise ValidationError(f"Unsupported content type '{content_type}'.")

    tone = str(payload.get("tone") or "professional").strip()
    if tone not in TONE_GUIDES:
        raise ValidationError(f"Unsupported tone '{tone}'.")

    return {
        "previous_content": previous_content,
        "instruction": instruction,
        "content_type": content_type,
        "tone": tone,
        "topic": str(payload.get("topic") or "").strip(),
        "provider": str(payload.get("provider") or "auto").strip().lower(),
        "model": str(payload.get("model") or "").strip(),
        "api_key": str(payload.get("api_key") or "").strip(),
    }


def parse_variation_seed(raw: Optional[object]) -> int:
    """Safely parse optional variation seed integer."""
    if raw is None or raw == "":
        return 0
    try:
        value = int(raw)  # type: ignore[arg-type]
        return max(0, value)
    except (TypeError, ValueError):
        return 0
