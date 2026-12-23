"""Documented prompt templates, tone style guides, and refinement builders.

Each content type defines an explicit structural blueprint, audience framing,
and formatting rules so every supported AI backend (OpenAI, Google Gemini,
HuggingFace, or Offline Demo) receives consistent, high-signal instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ContentTypeSpec:
    """Specification and prompt template for a supported content format."""

    key: str
    label: str
    description: str
    system_role: str
    structure_instructions: str
    default_word_ranges: Dict[str, str]


@dataclass(frozen=True)
class ToneSpec:
    """Tone directive injected into system and user prompts."""

    key: str
    label: str
    directive: str


@dataclass(frozen=True)
class PromptBundle:
    """Complete assembled prompt payload sent to an AI provider."""

    system_prompt: str
    user_prompt: str
    content_type: str
    tone: str
    length: str


CONTENT_TYPES: Dict[str, ContentTypeSpec] = {
    "blog_post": ContentTypeSpec(
        key="blog_post",
        label="Blog Post",
        description="Structured long-form article with headline, subheadings, insights, and CTA.",
        system_role=(
            "You are a senior editorial writer and content strategist who crafts "
            "engaging, well-structured, reader-first blog articles."
        ),
        structure_instructions=(
            "Format the output in clean Markdown with:\n"
            "1. A compelling H1 title (`# Title`) that sparks curiosity.\n"
            "2. An opening hook paragraph (2-3 sentences) framing why the topic matters now.\n"
            "3. Three to four logical H2 sections (`## Heading`) with concrete insights, "
            "practical examples, or mini-frameworks.\n"
            "4. A scannable bulleted **Key Takeaways** section.\n"
            "5. A brief concluding paragraph ending with a clear Call to Action (CTA)."
        ),
        default_word_ranges={
            "short": "300-400 words",
            "medium": "550-750 words",
            "long": "900-1200 words",
        },
    ),
    "social_caption": ContentTypeSpec(
        key="social_caption",
        label="Social Media Caption",
        description="Scroll-stopping social caption with hook, value body, CTA, and hashtags.",
        system_role=(
            "You are a social media copywriter specializing in high-retention hooks, "
            "thumb-stopping micro-copy, and organic audience engagement."
        ),
        structure_instructions=(
            "Format the output for immediate copy-paste publishing:\n"
            "1. Line 1: A punchy opening hook (question, bold claim, or surprising stat).\n"
            "2. Body: 2-4 short, readable lines with clean line breaks delivering one clear idea.\n"
            "3. Engagement prompt or CTA inviting comments, saves, or clicks.\n"
            "4. 3 to 5 relevant, non-spammy hashtags on the final line."
        ),
        default_word_ranges={
            "short": "40-70 words",
            "medium": "80-140 words",
            "long": "150-220 words",
        },
    ),
    "text_summary": ContentTypeSpec(
        key="text_summary",
        label="Text Summary",
        description="Crisp executive summary with TL;DR, key bullet points, and bottom line.",
        system_role=(
            "You are an executive briefing analyst skilled at distilling complex topics "
            "and source material into accurate, zero-fluff summaries."
        ),
        structure_instructions=(
            "Format the summary clearly in Markdown:\n"
            "1. **TL;DR**: A crisp 1-2 sentence synthesis of the core message.\n"
            "2. **Key Points**: 3-5 concise bullet points capturing the most important facts, "
            "mechanisms, or arguments.\n"
            "3. **Bottom Line**: One practical takeaway or implication for the reader."
        ),
        default_word_ranges={
            "short": "80-120 words",
            "medium": "140-220 words",
            "long": "240-350 words",
        },
    ),
    "email_newsletter": ContentTypeSpec(
        key="email_newsletter",
        label="Email Newsletter",
        description="Conversion-ready email with subject line, preview text, body, and CTA.",
        system_role=(
            "You are a lifecycle email marketer known for high open rates, clear "
            "storytelling, and respectful, high-converting calls to action."
        ),
        structure_instructions=(
            "Format the email with clearly labeled sections:\n"
            "1. **Subject Line**: Concise and curiosity-driven (under 55 characters).\n"
            "2. **Preview Text**: Complementary snippet (under 90 characters).\n"
            "3. **Body**: Warm greeting, focused narrative around the topic, and 2-3 "
            "scannable bullet highlights.\n"
            "4. **Call to Action**: One primary button/link text plus a brief sign-off."
        ),
        default_word_ranges={
            "short": "120-180 words",
            "medium": "200-300 words",
            "long": "320-450 words",
        },
    ),
    "ad_copy": ContentTypeSpec(
        key="ad_copy",
        label="Ad Copy & Taglines",
        description="Campaign copy with headline options, value proposition, and CTA variants.",
        system_role=(
            "You are a performance marketing copywriter focused on clear value "
            "propositions, customer pain-point alignment, and measurable conversion."
        ),
        structure_instructions=(
            "Format the campaign output cleanly:\n"
            "1. **Headline Options**: 3 distinct, punchy headlines.\n"
            "2. **Primary Copy**: Problem -> Solution -> Benefit narrative.\n"
            "3. **CTA Variations**: 2 action-oriented button labels."
        ),
        default_word_ranges={
            "short": "60-100 words",
            "medium": "100-160 words",
            "long": "170-240 words",
        },
    ),
}


TONE_GUIDES: Dict[str, ToneSpec] = {
    "professional": ToneSpec(
        key="professional",
        label="Professional",
        directive=(
            "Adopt an authoritative, polished, and trustworthy voice. Use clear, "
            "precise phrasing; avoid slang, excessive exclamation marks, or hype."
        ),
    ),
    "casual": ToneSpec(
        key="casual",
        label="Casual & Friendly",
        directive=(
            "Write like a thoughtful peer having a conversation over coffee. Use natural "
            "contractions, warm phrasing, and approachable everyday language."
        ),
    ),
    "persuasive": ToneSpec(
        key="persuasive",
        label="Persuasive",
        directive=(
            "Emphasize tangible outcomes, urgency, and reader benefits. Use strong active "
            "verbs and credible framing that motivates immediate action."
        ),
    ),
    "witty": ToneSpec(
        key="witty",
        label="Witty & Playful",
        directive=(
            "Infuse clever observations, light humor, and energetic rhythm while keeping "
            "the core message sharp and genuinely useful."
        ),
    ),
    "inspirational": ToneSpec(
        key="inspirational",
        label="Inspirational",
        directive=(
            "Use uplifting, forward-looking language that connects practical ideas to "
            "meaningful human ambition and momentum."
        ),
    ),
    "technical": ToneSpec(
        key="technical",
        label="Technical & Analytical",
        directive=(
            "Prioritize precision, concrete mechanisms, trade-offs, and structured logic. "
            "Avoid vague marketing fluff."
        ),
    ),
}


LENGTH_OPTIONS: Dict[str, str] = {
    "short": "Short (Concise)",
    "medium": "Medium (Balanced)",
    "long": "Long (Detailed)",
}


REFINEMENT_PRESETS: List[Dict[str, str]] = [
    {
        "id": "concise",
        "label": "Make More Concise",
        "instruction": "Tighten the writing by ~30%, removing filler while keeping every key insight and the CTA.",
    },
    {
        "id": "examples",
        "label": "Add Concrete Examples",
        "instruction": "Enrich the draft with specific, realistic examples or actionable details.",
    },
    {
        "id": "stronger_hook",
        "label": "Strengthen Hook & CTA",
        "instruction": "Rewrite the opening hook to be significantly more compelling and sharpen the closing CTA.",
    },
    {
        "id": "simpler",
        "label": "Simplify Language",
        "instruction": "Rewrite using simpler, plain-English sentences suitable for a broad general audience.",
    },
]


def build_generation_prompt(
    topic: str,
    content_type: str,
    tone: str,
    length: str = "medium",
    audience: str = "",
    keywords: str = "",
    variation_seed: Optional[int] = None,
) -> PromptBundle:
    """Assemble system and user prompts from documented templates.

    Args:
        topic: Primary subject, prompt, or source text to summarize/write about.
        content_type: Key in CONTENT_TYPES.
        tone: Key in TONE_GUIDES.
        length: One of 'short', 'medium', 'long'.
        audience: Optional target audience description.
        keywords: Optional comma-separated keywords or hashtags to weave in.
        variation_seed: Optional integer passed on regeneration to encourage fresh angles.

    Returns:
        PromptBundle containing the complete system and user prompts.
    """
    if content_type not in CONTENT_TYPES:
        raise ValueError(f"Unsupported content type: {content_type!r}")
    if tone not in TONE_GUIDES:
        raise ValueError(f"Unsupported tone: {tone!r}")
    if length not in LENGTH_OPTIONS:
        raise ValueError(f"Unsupported length: {length!r}")

    ct_spec = CONTENT_TYPES[content_type]
    tone_spec = TONE_GUIDES[tone]
    target_range = ct_spec.default_word_ranges[length]

    system_prompt = (
        f"{ct_spec.system_role}\n\n"
        f"TONE DIRECTIVE ({tone_spec.label}):\n"
        f"{tone_spec.directive}\n\n"
        "QUALITY RULES:\n"
        "- Produce original, coherent, publication-ready content.\n"
        "- Do not include meta-commentary like 'Here is your blog post:' before the output.\n"
        "- Respect the requested format and target length closely."
    )

    user_parts = [
        f"Content Type: {ct_spec.label}",
        f"Tone: {tone_spec.label}",
        f"Target Length: {target_range}",
        f"\nTopic / Input Prompt:\n{topic.strip()}",
    ]

    if audience.strip():
        user_parts.append(f"\nTarget Audience: {audience.strip()}")
    if keywords.strip():
        user_parts.append(f"\nMust-Include Keywords / Themes: {keywords.strip()}")

    user_parts.append(f"\nStructural Blueprint:\n{ct_spec.structure_instructions}")

    if variation_seed is not None and variation_seed > 0:
        user_parts.append(
            f"\nRegeneration Note (Attempt #{variation_seed + 1}): "
            "Take a noticeably fresh angle, opening hook, and phrasing compared to earlier drafts."
        )

    return PromptBundle(
        system_prompt=system_prompt,
        user_prompt="\n".join(user_parts),
        content_type=content_type,
        tone=tone,
        length=length,
    )


def build_refinement_prompt(
    previous_content: str,
    instruction: str,
    content_type: str,
    tone: str,
    topic: str = "",
) -> PromptBundle:
    """Build a prompt that refines existing generated content according to user feedback."""
    if content_type not in CONTENT_TYPES:
        raise ValueError(f"Unsupported content type: {content_type!r}")
    if tone not in TONE_GUIDES:
        raise ValueError(f"Unsupported tone: {tone!r}")

    ct_spec = CONTENT_TYPES[content_type]
    tone_spec = TONE_GUIDES[tone]

    system_prompt = (
        f"{ct_spec.system_role}\n\n"
        f"TONE DIRECTIVE ({tone_spec.label}):\n"
        f"{tone_spec.directive}\n\n"
        "REFINEMENT RULES:\n"
        "- Revise the provided draft to fulfill the user's refinement instruction.\n"
        "- Preserve factual alignment with the original topic and maintain clean formatting.\n"
        "- Return ONLY the revised content without preamble or explanations."
    )

    topic_line = f"Original Topic: {topic.strip()}\n" if topic.strip() else ""
    user_prompt = (
        f"Content Type: {ct_spec.label}\n"
        f"Tone: {tone_spec.label}\n"
        f"{topic_line}\n"
        f"Refinement Instruction:\n{instruction.strip()}\n\n"
        f"Current Draft:\n---\n{previous_content.strip()}\n---"
    )

    return PromptBundle(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        content_type=content_type,
        tone=tone,
        length="medium",
    )


def get_template_catalog() -> Dict[str, object]:
    """Return serializable metadata for UI dropdowns and documentation."""
    return {
        "content_types": [
            {
                "key": spec.key,
                "label": spec.label,
                "description": spec.description,
                "word_ranges": spec.default_word_ranges,
            }
            for spec in CONTENT_TYPES.values()
        ],
        "tones": [
            {"key": spec.key, "label": spec.label, "directive": spec.directive}
            for spec in TONE_GUIDES.values()
        ],
        "lengths": [{"key": k, "label": v} for k, v in LENGTH_OPTIONS.items()],
        "refinement_presets": REFINEMENT_PRESETS,
    }
