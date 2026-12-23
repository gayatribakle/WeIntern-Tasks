"""Unified AI backend providers with authentication, error handling, and demo fallback.

Supports:
- OpenAI (Chat Completions API via `openai`)
- Google Gemini (`google-genai` SDK)
- HuggingFace Inference API (`huggingface_hub.InferenceClient`)
- Offline Demo Engine (for key-free UI evaluation & deterministic testing)
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.prompts import PromptBundle


class ProviderError(RuntimeError):
    """Raised when an AI backend fails authentication, quota, network, or output checks."""

    def __init__(self, message: str, status_code: int = 502, provider: str = "unknown") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.provider = provider


@dataclass(frozen=True)
class GenerationResult:
    """Normalized output returned by every AI backend provider."""

    content: str
    provider: str
    model: str
    is_demo: bool
    prompt_bundle: PromptBundle


PROVIDER_CATALOG: List[Dict[str, object]] = [
    {
        "key": "auto",
        "label": "Auto (Configured Key or Demo)",
        "default_model": "",
        "env_vars": ["OPENAI_API_KEY", "GEMINI_API_KEY", "HF_TOKEN"],
        "requires_key": False,
    },
    {
        "key": "openai",
        "label": "OpenAI (GPT-4o / GPT-4)",
        "default_model": "gpt-4o-mini",
        "env_vars": ["OPENAI_API_KEY"],
        "requires_key": True,
    },
    {
        "key": "gemini",
        "label": "Google Gemini",
        "default_model": "gemini-3.5-flash-lite",
        "env_vars": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "requires_key": True,
    },
    {
        "key": "huggingface",
        "label": "HuggingFace Inference API",
        "default_model": "meta-llama/Llama-3.1-8B-Instruct",
        "env_vars": ["HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN"],
        "requires_key": True,
    },
    {
        "key": "demo",
        "label": "Offline Demo Mode (No API Key)",
        "default_model": "template-demo-v1",
        "env_vars": [],
        "requires_key": False,
    },
]

SUPPORTED_PROVIDERS = {item["key"] for item in PROVIDER_CATALOG}


def get_provider_status() -> Dict[str, object]:
    """Return configured backend status without exposing any secret values."""
    configured = {
        "openai": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        "gemini": bool((os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()),
        "huggingface": bool((os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()),
    }
    return {
        "providers": PROVIDER_CATALOG,
        "configured": configured,
        "active_default": _resolve_auto_provider(configured),
    }


def _resolve_auto_provider(configured: Optional[Dict[str, bool]] = None) -> str:
    if configured is None:
        configured = {
            "openai": bool(os.getenv("OPENAI_API_KEY", "").strip()),
            "gemini": bool((os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()),
            "huggingface": bool((os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()),
        }
    for candidate in ("gemini", "openai", "huggingface"):
        if configured.get(candidate):
            return candidate
    return "demo"


def _resolve_api_key(provider: str, user_api_key: str = "") -> str:
    if user_api_key.strip():
        return user_api_key.strip()
    if provider == "openai":
        return os.getenv("OPENAI_API_KEY", "").strip()
    if provider == "gemini":
        return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if provider == "huggingface":
        return (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()
    return ""


def _map_sdk_error(exc: Exception, provider: str) -> ProviderError:
    """Translate provider SDK exceptions into user-friendly, safe error messages."""
    raw = str(exc).strip() or type(exc).__name__
    lowered = raw.lower()
    if "401" in lowered or "invalid_api_key" in lowered or "authentication" in lowered or "unauthorized" in lowered or "api key not valid" in lowered:
        return ProviderError(
            f"{provider.title()} authentication failed. Please verify your API key.",
            status_code=401,
            provider=provider,
        )
    if "402" in lowered or "pre-paid credits" in lowered or "payment" in lowered:
        return ProviderError(
            f"{provider.title()} requires active credits or subscription for Inference Providers.",
            status_code=402,
            provider=provider,
        )
    if "429" in lowered or "rate limit" in lowered or "quota" in lowered or "resource_exhausted" in lowered:
        return ProviderError(
            f"{provider.title()} rate limit or quota exceeded. Wait a moment or check your plan limits.",
            status_code=429,
            provider=provider,
        )
    if "timeout" in lowered or "timed out" in lowered or "connection" in lowered:
        return ProviderError(
            f"Could not reach {provider.title()} API (network timeout or connection error).",
            status_code=504,
            provider=provider,
        )
    return ProviderError(
        f"{provider.title()} generation error: {raw[:220]}",
        status_code=502,
        provider=provider,
    )


def _generate_openai(prompt: PromptBundle, api_key: str, model: str, temperature: float) -> str:
    if not api_key:
        raise ProviderError(
            "OpenAI API key is missing. Set OPENAI_API_KEY or paste a key in the API Settings panel.",
            status_code=401,
            provider="openai",
        )
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise ProviderError(
            "The 'openai' package is not installed. Run `pip install openai`.",
            status_code=500,
            provider="openai",
        ) from exc

    chosen_model = model or "gpt-4o-mini"
    try:
        client = OpenAI(api_key=api_key, timeout=45.0)
        response = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {"role": "system", "content": prompt.system_prompt},
                {"role": "user", "content": prompt.user_prompt},
            ],
            temperature=temperature,
        )
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise ProviderError("OpenAI returned an empty response.", status_code=502, provider="openai")
        return text
    except ProviderError:
        raise
    except Exception as exc:
        raise _map_sdk_error(exc, "openai") from exc


def _generate_gemini(prompt: PromptBundle, api_key: str, model: str, temperature: float) -> str:
    if not api_key:
        raise ProviderError(
            "Google Gemini API key is missing. Set GEMINI_API_KEY or paste a key in the API Settings panel.",
            status_code=401,
            provider="gemini",
        )
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except ImportError as exc:
        raise ProviderError(
            "The 'google-genai' package is not installed. Run `pip install google-genai`.",
            status_code=500,
            provider="gemini",
        ) from exc

    chosen_model = model or "gemini-3.5-flash-lite"
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=chosen_model,
            contents=prompt.user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=prompt.system_prompt,
                temperature=temperature,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise ProviderError("Google Gemini returned an empty response.", status_code=502, provider="gemini")
        return text
    except ProviderError:
        raise
    except Exception as exc:
        raise _map_sdk_error(exc, "gemini") from exc


def _generate_huggingface(prompt: PromptBundle, api_key: str, model: str, temperature: float) -> str:
    if not api_key:
        raise ProviderError(
            "HuggingFace token is missing. Set HF_TOKEN or paste a token in the API Settings panel.",
            status_code=401,
            provider="huggingface",
        )
    try:
        import requests  # type: ignore
    except ImportError as exc:
        raise ProviderError(
            "The 'requests' package is not installed. Run `pip install requests`.",
            status_code=500,
            provider="huggingface",
        ) from exc

    chosen_model = model or "meta-llama/Llama-3.1-8B-Instruct"
    try:
        resp = requests.post(
            "https://router.huggingface.co/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": chosen_model,
                "messages": [
                    {"role": "system", "content": prompt.system_prompt},
                    {"role": "user", "content": prompt.user_prompt},
                ],
                "max_tokens": 1100,
                "temperature": max(0.1, min(temperature, 1.2)),
            },
            timeout=45.0,
        )
        if not resp.ok:
            detail = ""
            try:
                err_json = resp.json()
                err_obj = err_json.get("error", err_json)
                detail = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
            except Exception:
                detail = resp.text[:200]
            if resp.status_code == 401:
                raise ProviderError("HuggingFace authentication failed. Please verify HF_TOKEN.", status_code=401, provider="huggingface")
            if resp.status_code == 402:
                raise ProviderError(f"HuggingFace Inference Providers credit required: {detail[:180]}", status_code=402, provider="huggingface")
            if resp.status_code == 429:
                raise ProviderError("HuggingFace rate limit exceeded. Wait a moment and retry.", status_code=429, provider="huggingface")
            raise ProviderError(f"HuggingFace error ({resp.status_code}): {detail[:200]}", status_code=502, provider="huggingface")

        payload = resp.json()
        text = (payload["choices"][0]["message"]["content"] or "").strip()
        if not text:
            raise ProviderError("HuggingFace returned an empty response.", status_code=502, provider="huggingface")
        return text
    except ProviderError:
        raise
    except Exception as exc:
        raise _map_sdk_error(exc, "huggingface") from exc


def _extract_topic_core(prompt: PromptBundle) -> Dict[str, str]:
    """Pull topic, audience, keywords, and variation index from a PromptBundle for Demo Mode."""
    topic_match = re.search(
        r"Topic / Input Prompt:\n(.*?)(?=\n\n(?:Target Audience:|Must-Include Keywords|Structural Blueprint:)|\Z)",
        prompt.user_prompt,
        re.S,
    )
    topic = topic_match.group(1).strip() if topic_match else "Modern Productivity & AI Workflows"

    aud_match = re.search(r"Target Audience:\s*(.+)", prompt.user_prompt)
    audience = aud_match.group(1).strip() if aud_match else "forward-thinking professionals and teams"

    kw_match = re.search(r"Must-Include Keywords / Themes:\s*(.+)", prompt.user_prompt)
    keywords_raw = kw_match.group(1).strip() if kw_match else ""

    attempt_match = re.search(r"Attempt #(\d+)", prompt.user_prompt)
    attempt = int(attempt_match.group(1)) if attempt_match else 1

    return {
        "topic": topic,
        "audience": audience,
        "keywords": keywords_raw,
        "attempt": str(attempt),
    }


def _clip_words(text: str, max_chars: int = 65) -> str:
    """Shorten text cleanly on a word boundary without mid-word truncation."""
    clean = re.sub(r"\s+", " ", text).strip().rstrip(".")
    if len(clean) <= max_chars:
        return clean
    clipped = clean[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-")
    return f"{clipped}..." if clipped else clean[:max_chars]


def _demo_tone_phrases(tone: str) -> Dict[str, str]:
    mapping = {
        "professional": {
            "hook": "Organizations that approach this shift systematically gain a measurable operational edge.",
            "style": "structured, evidence-backed",
            "cta": "Evaluate one high-impact workflow this week and measure the baseline before scaling.",
        },
        "casual": {
            "hook": "Let's be honest—most teams overcomplicate this when a few simple habits do the heavy lifting.",
            "style": "practical, no-jargon",
            "cta": "Try one of these ideas today and share what clicked for you!",
        },
        "persuasive": {
            "hook": "Every week spent on fragmented manual work leaves real time, clarity, and growth on the table.",
            "style": "high-leverage, outcome-focused",
            "cta": "Start today: pick your highest-leverage bottleneck and put this framework to work immediately.",
        },
        "witty": {
            "hook": "Spoiler alert: working harder with yesterday's playbook is just a very polite way of burning out.",
            "style": "sharp, memorable",
            "cta": "Ditch the busywork, keep the wins, and let us know your favorite shortcut below.",
        },
        "inspirational": {
            "hook": "Meaningful breakthroughs rarely arrive all at once—they begin the moment we rethink what is possible.",
            "style": "visionary, empowering",
            "cta": "Take the first bold step this week and build momentum one deliberate milestone at a time.",
        },
        "technical": {
            "hook": "Reliable outcomes depend on deterministic inputs, explicit constraints, and tight feedback loops.",
            "style": "mechanistic, specification-driven",
            "cta": "Benchmark baseline latency and output quality before rolling changes into production.",
        },
    }
    return mapping.get(tone, mapping["professional"])


def _generate_demo_content(prompt: PromptBundle, is_refinement: bool = False, previous_content: str = "", instruction: str = "") -> str:
    """Deterministic, topic-aware Offline Demo generator for testing without API keys."""
    if is_refinement and previous_content:
        return _refine_demo_content(previous_content, instruction, prompt.tone)

    meta = _extract_topic_core(prompt)
    topic = meta["topic"]
    short_topic = _clip_words(topic, 70)
    subject_topic = _clip_words(topic, 38)
    audience = meta["audience"]
    attempt = int(meta["attempt"])
    tone_bits = _demo_tone_phrases(prompt.tone)

    kw_list = [k.strip().lstrip("#") for k in meta["keywords"].split(",") if k.strip()] if meta["keywords"] else []
    kw_note = f" Anchoring on {', '.join(kw_list)} keeps execution aligned." if kw_list else ""
    hashtags = " ".join(f"#{re.sub(r'[^A-Za-z0-9]+', '', k)}" for k in kw_list[:4]) if kw_list else "#AIWorkflows #ContentStrategy #Productivity #Innovation"

    angle_variants = [
        "Why Execution Speed Matters",
        "From Complexity to Clarity",
        "The Practical Playbook",
    ]
    angle = angle_variants[(attempt - 1) % len(angle_variants)]

    if prompt.content_type == "blog_post":
        extra_section = ""
        if prompt.length == "long":
            extra_section = (
                f"\n## Measuring Real-World Impact\n"
                f"To sustain momentum around **{short_topic}**, track leading indicators such as cycle time, "
                f"consistency, and audience engagement rather than vanity metrics. Tight feedback loops allow "
                f"{audience} to iterate weekly with confidence.{kw_note}\n"
            )
        elif prompt.length == "short":
            return (
                f"# {short_topic}: {angle}\n\n"
                f"{tone_bits['hook']} For {audience}, mastering this area comes down to focused execution.{kw_note}\n\n"
                f"## Core Principles That Work\n"
                f"1. **Clarify the outcome first**: Define what success looks like before choosing tools.\n"
                f"2. **Standardize repeatable steps**: Replace ad-hoc effort with a {tone_bits['style']} checklist.\n"
                f"3. **Review and refine**: Iterate quickly based on real feedback.\n\n"
                f"**Call to Action:** {tone_bits['cta']}"
            )

        return (
            f"# {short_topic}: {angle}\n\n"
            f"{tone_bits['hook']} When {audience} approach **{short_topic}** with clear intent instead of guesswork, "
            f"results compound quickly.{kw_note}\n\n"
            f"## Why Traditional Approaches Fall Short\n"
            f"Most initiatives stall not from a lack of ambition, but from fragmented workflows and unclear priorities. "
            f"Without a repeatable system, teams spend more energy coordinating work than delivering value.\n\n"
            f"## A {tone_bits['style'].title()} Framework\n"
            f"High-performing teams focus on three high-leverage habits:\n"
            f"- **Start with the bottleneck**: Focus effort where friction is highest rather than optimizing everything at once.\n"
            f"- **Design for clarity**: Make expectations, inputs, and ownership explicit from day one.\n"
            f"- **Iterate in small cycles**: Ship, gather signals, and refine continuously.\n"
            f"{extra_section}\n"
            f"## Key Takeaways\n"
            f"- Tie **{short_topic}** to a measurable outcome for {audience}.\n"
            f"- Replace one-off heroics with a documented, repeatable process.\n"
            f"- Review progress consistently so small improvements compound.\n\n"
            f"## Next Step\n"
            f"{tone_bits['cta']}"
        )

    if prompt.content_type == "social_caption":
        hooks = [
            f"Here is the shift most teams miss about {short_topic}:",
            f"A quick reality check on {short_topic}:",
            f"What actually moves the needle for {audience}?",
        ]
        hook = hooks[(attempt - 1) % len(hooks)]
        return (
            f"{hook} {tone_bits['hook']}\n\n"
            f"For {audience}, the real unlock isn't doing more—it's adopting a {tone_bits['style']} approach "
            f"that turns daily effort into consistent momentum.{kw_note}\n\n"
            f"{tone_bits['cta']}\n\n"
            f"{hashtags}"
        )

    if prompt.content_type == "text_summary":
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", topic.strip()) if s.strip()]
        tldr = sentences[0] if sentences else short_topic
        return (
            f"**TL;DR:** {tldr}{kw_note}\n\n"
            f"**Key Points:**\n"
            f"- **Core Mechanism:** {tone_bits['hook']}\n"
            f"- **Operational Benefit:** Tailored for {audience} seeking a {tone_bits['style']} workflow with higher reliability.\n"
            f"- **Practical Safeguard:** Regular validation checkpoints keep quality aligned as usage scales.\n\n"
            f"**Bottom Line:** {tone_bits['cta']}"
        )

    if prompt.content_type == "email_newsletter":
        return (
            f"**Subject Line:** Smarter insights: {subject_topic}\n"
            f"**Preview Text:** Practical takeaways for {audience[:50]} — 2-minute read.\n\n"
            f"Hi there,\n\n"
            f"{tone_bits['hook']}\n\n"
            f"This week we're spotlighting **{short_topic}**—and how {audience} can apply a "
            f"{tone_bits['style']} approach without adding extra overhead.{kw_note}\n\n"
            f"**Three quick wins to apply today:**\n"
            f"- Audit your current workflow and remove one unnecessary handoff.\n"
            f"- Standardize your core template so quality stays consistent.\n"
            f"- Run a 15-minute weekly review to double down on what worked.\n\n"
            f"**Call to Action:** {tone_bits['cta']}\n\n"
            f"Best regards,\nThe Editorial Team"
        )

    # ad_copy
    return (
        f"**Headline Options:**\n"
        f"1. Master {subject_topic} Without the Guesswork\n"
        f"2. Built for {audience.title()}: Faster, Clearer Results\n"
        f"3. Turn {subject_topic} Into Your Edge\n\n"
        f"**Primary Copy:**\n"
        f"{tone_bits['hook']} Stop losing hours to fragmented processes. Adopt a {tone_bits['style']} solution "
        f"designed for {audience} who expect measurable results.{kw_note}\n\n"
        f"**CTA Variations:**\n"
        f"- Get Started Free\n"
        f"- See It in Action"
    )


def _refine_demo_content(previous_content: str, instruction: str, tone: str) -> str:
    lowered = instruction.lower()
    lines = [ln for ln in previous_content.splitlines()]

    if "concise" in lowered or "shorter" in lowered or "tighten" in lowered:
        kept = [ln for ln in lines if ln.strip()][: max(4, len(lines) // 2)]
        return "\n".join(kept) + "\n\n*(Refined for conciseness while preserving core message.)*"

    if "example" in lowered:
        return (
            previous_content.rstrip()
            + "\n\n### Practical Example\n"
            + "For instance, a product marketing team applying this workflow reduced draft turnaround "
            + "from 3 hours to 25 minutes by pairing structured prompt templates with a two-pass review."
        )

    if "hook" in lowered or "cta" in lowered:
        tone_bits = _demo_tone_phrases(tone)
        body_lines = lines[1:] if len(lines) > 1 else lines
        return (
            f"**Attention-Grabbing Hook:** {tone_bits['hook']}\n\n"
            + "\n".join(body_lines).strip()
            + f"\n\n**Sharpened CTA:** {tone_bits['cta']}"
        )

    if "simple" in lowered or "plain" in lowered or "simpler" in lowered:
        simplified = previous_content.replace("operational edge", "clear advantage").replace("fragmented workflows", "scattered steps")
        return simplified + "\n\n*(Simplified for clear, everyday readability.)*"

    return (
        previous_content.rstrip()
        + f"\n\n**Refinement Applied ({instruction.strip()}):**\n"
        + "Updated phrasing, pacing, and emphasis to align closely with your instruction."
    )


def run_generation(
    prompt: PromptBundle,
    provider: str = "auto",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.7,
    is_refinement: bool = False,
    previous_content: str = "",
    refinement_instruction: str = "",
) -> GenerationResult:
    """Execute a generation or refinement prompt against the selected AI provider."""
    normalized_provider = (provider or "auto").strip().lower()
    if normalized_provider not in SUPPORTED_PROVIDERS:
        raise ProviderError(
            f"Unsupported AI provider '{normalized_provider}'.",
            status_code=400,
            provider=normalized_provider,
        )

    if normalized_provider == "auto":
        # If user pasted an explicit key, infer or use configured order; otherwise check env vars
        resolved_provider = _resolve_auto_provider()
    else:
        resolved_provider = normalized_provider

    if resolved_provider == "demo":
        text = _generate_demo_content(
            prompt,
            is_refinement=is_refinement,
            previous_content=previous_content,
            instruction=refinement_instruction,
        )
        return GenerationResult(
            content=text,
            provider="demo",
            model="template-demo-v1",
            is_demo=True,
            prompt_bundle=prompt,
        )

    resolved_key = _resolve_api_key(resolved_provider, api_key)

    if resolved_provider == "openai":
        chosen_model = model or "gpt-4o-mini"
        text = _generate_openai(prompt, resolved_key, chosen_model, temperature)
    elif resolved_provider == "gemini":
        chosen_model = model or "gemini-3.5-flash-lite"
        text = _generate_gemini(prompt, resolved_key, chosen_model, temperature)
    elif resolved_provider == "huggingface":
        chosen_model = model or "meta-llama/Llama-3.1-8B-Instruct"
        text = _generate_huggingface(prompt, resolved_key, chosen_model, temperature)
    else:
        raise ProviderError(f"Unsupported provider '{resolved_provider}'.", status_code=400, provider=resolved_provider)

    return GenerationResult(
        content=text,
        provider=resolved_provider,
        model=chosen_model,
        is_demo=False,
        prompt_bundle=prompt,
    )
