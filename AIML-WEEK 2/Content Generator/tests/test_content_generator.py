"""Automated test suite for ContentCraft AI (Task 3)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app import create_app
from src.prompts import (
    CONTENT_TYPES,
    TONE_GUIDES,
    build_generation_prompt,
    build_refinement_prompt,
)
from src.providers import ProviderError, run_generation
from src.utils import compute_content_metrics


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_prompt_templates_cover_all_types_and_tones():
    for ct_key in CONTENT_TYPES:
        for tone_key in TONE_GUIDES:
            bundle = build_generation_prompt(
                topic="Remote work productivity rituals",
                content_type=ct_key,
                tone=tone_key,
                length="medium",
                audience="distributed software teams",
                keywords="async, focus",
                variation_seed=1,
            )
            assert CONTENT_TYPES[ct_key].label in bundle.user_prompt
            assert TONE_GUIDES[tone_key].label in bundle.system_prompt
            assert "distributed software teams" in bundle.user_prompt
            assert "async, focus" in bundle.user_prompt
            assert "Attempt #2" in bundle.user_prompt


def test_refinement_prompt_includes_draft_and_instruction():
    bundle = build_refinement_prompt(
        previous_content="Initial draft content about cloud costs.",
        instruction="Make it more concise and add a bold CTA.",
        content_type="blog_post",
        tone="persuasive",
        topic="Cloud cost optimization",
    )
    assert "Initial draft content about cloud costs." in bundle.user_prompt
    assert "Make it more concise and add a bold CTA." in bundle.user_prompt
    assert "Persuasive" in bundle.system_prompt


def test_metrics_computation_accuracy():
    empty = compute_content_metrics("")
    assert empty.word_count == 0
    assert empty.char_count == 0
    assert empty.paragraph_count == 0

    sample = "Hello world!\n\nThis is a well-structured test paragraph."
    metrics = compute_content_metrics(sample)
    assert metrics.word_count == 8
    assert metrics.char_count == len(sample)
    assert metrics.char_count_no_spaces == len("Helloworld!Thisisawell-structuredtestparagraph.")
    assert metrics.paragraph_count == 2
    assert metrics.reading_time_seconds >= 5


def test_index_and_metadata_routes(client):
    home = client.get("/")
    assert home.status_code == 200
    assert b"ContentCraft AI" in home.data

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    templates = client.get("/api/templates")
    assert templates.status_code == 200
    data = templates.get_json()
    assert len(data["content_types"]) >= 2
    assert len(data["tones"]) >= 4


def test_generate_demo_across_diverse_types_and_tones(client):
    cases = [
        ("blog_post", "professional", "Sustainable packaging in modern e-commerce"),
        ("social_caption", "witty", "Launching a distraction-free writing timer for devs"),
        ("text_summary", "technical", "Vector databases enable fast semantic nearest-neighbor retrieval"),
        ("email_newsletter", "persuasive", "Announcing Q4 automation templates for busy marketers"),
    ]
    for ctype, tone, topic in cases:
        resp = client.post(
            "/api/generate",
            json={
                "topic": topic,
                "content_type": ctype,
                "tone": tone,
                "length": "medium",
                "provider": "demo",
            },
        )
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["is_demo"] is True
        assert body["content"].strip()
        assert body["metrics"]["word_count"] > 15
        assert body["metrics"]["char_count"] == len(body["content"])
        assert "system" in body["prompt"]
        assert "user" in body["prompt"]


def test_regenerate_and_refine_flow(client):
    first = client.post(
        "/api/generate",
        json={
            "topic": "AI-assisted customer onboarding",
            "content_type": "social_caption",
            "tone": "casual",
            "provider": "demo",
            "variation_seed": 0,
        },
    )
    assert first.status_code == 200
    first_text = first.get_json()["content"]

    second = client.post(
        "/api/generate",
        json={
            "topic": "AI-assisted customer onboarding",
            "content_type": "social_caption",
            "tone": "casual",
            "provider": "demo",
            "variation_seed": 1,
        },
    )
    assert second.status_code == 200
    assert second.get_json()["content"] != first_text

    refined = client.post(
        "/api/refine",
        json={
            "previous_content": first_text,
            "instruction": "Add concrete examples",
            "content_type": "social_caption",
            "tone": "casual",
            "topic": "AI-assisted customer onboarding",
            "provider": "demo",
        },
    )
    assert refined.status_code == 200
    refined_body = refined.get_json()
    assert "Practical Example" in refined_body["content"]
    assert refined_body["metrics"]["word_count"] > first.get_json()["metrics"]["word_count"]


def test_validation_errors(client):
    # Empty topic
    r1 = client.post("/api/generate", json={"topic": "   ", "content_type": "blog_post", "tone": "professional"})
    assert r1.status_code == 400
    assert "enter a topic" in r1.get_json()["error"].lower()

    # Too short topic
    r2 = client.post("/api/generate", json={"topic": "AI", "content_type": "blog_post", "tone": "professional"})
    assert r2.status_code == 400

    # Invalid content type
    r3 = client.post("/api/generate", json={"topic": "Valid topic", "content_type": "poem", "tone": "professional"})
    assert r3.status_code == 400

    # Invalid JSON
    r4 = client.post("/api/generate", data="not-json", content_type="application/json")
    assert r4.status_code == 400

    # Empty refinement draft
    r5 = client.post("/api/refine", json={"previous_content": "", "instruction": "Shorter"})
    assert r5.status_code == 400


def test_missing_api_keys_return_401(client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACEHUB_API_TOKEN", raising=False)

    for provider in ("openai", "gemini", "huggingface"):
        resp = client.post(
            "/api/generate",
            json={
                "topic": "Automated release notes",
                "content_type": "blog_post",
                "tone": "professional",
                "provider": provider,
            },
        )
        assert resp.status_code == 401
        assert "missing" in resp.get_json()["error"].lower()


def test_mocked_openai_provider_success_and_rate_limit():
    bundle = build_generation_prompt("Serverless architectures", "text_summary", "technical")

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="**TL;DR:** Serverless scales on demand."))]
    )

    with patch("openai.OpenAI", return_value=mock_client):
        result = run_generation(bundle, provider="openai", api_key="sk-test-123")
        assert result.is_demo is False
        assert result.provider == "openai"
        assert "Serverless scales on demand." in result.content

    mock_client.chat.completions.create.side_effect = RuntimeError("429 rate limit exceeded")
    with patch("openai.OpenAI", return_value=mock_client):
        with pytest.raises(ProviderError) as exc_info:
            run_generation(bundle, provider="openai", api_key="sk-test-123")
        assert exc_info.value.status_code == 429
