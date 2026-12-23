# ContentCraft AI — AI Content Generator (Task 3)

An AI-powered content generation studio built with **Python**, **Flask**, and a clean **SaaS Web UI** that produces structured **Blog Posts**, **Social Media Captions**, **Text Summaries**, **Email Newsletters**, and **Ad Copy** from user prompts.

It supports **OpenAI (GPT-4o / GPT-4)**, **Google Gemini**, and **HuggingFace Inference API** with secure authentication, plus an **Offline Demo Mode** so the UI, prompt templates, regeneration, refinement, and metrics can be evaluated immediately without an API key.

---

## Key Features

- **5 Structured Content Types**:
  - **Blog Post** (H1 title, opening hook, H2 sections, key takeaways, CTA)
  - **Social Media Caption** (scroll-stopping hook, value body, engagement prompt, hashtags)
  - **Text Summary** (TL;DR, key bullet points, bottom-line takeaway)
  - **Email Newsletter** (subject line, preview text, body narrative, highlights, CTA)
  - **Ad Copy & Taglines** (3 headline options, primary copy, 2 CTA variants)
- **6 Distinct Tones**: `Professional`, `Casual & Friendly`, `Persuasive`, `Witty & Playful`, `Inspirational`, and `Technical & Analytical`.
- **Length Control & Targeting**: Select `Short`, `Medium`, or `Long`, plus optional Target Audience and Keywords.
- **Regenerate & Refine Workflows**:
  - **Regenerate** (`↻`) passes an incremented `variation_seed` and elevated temperature for fresh angles.
  - **Refine** applies one-click presets (*Make More Concise*, *Add Concrete Examples*, *Strengthen Hook & CTA*, *Simplify Language*) or any custom refinement instruction.
- **Live Word & Character Metrics**: Displays Word Count, Character Count (with and without spaces), Paragraph Count, and Estimated Reading Time, updating live even in **Edit** mode.
- **Copy, Export & Prompt Transparency**: One-click **Copy to Clipboard**, `.md` file download, session draft history, and an **Inspect Engineered Prompt** drawer showing the exact system and user prompts.
- **Robust Error Handling**: Validates empty/short/oversized inputs (HTTP `400`), missing API credentials (HTTP `401`), rate limits (`429`), and network timeouts (`504`) with clear inline feedback.

---

## Project Structure

```text
task3_ai_content_generator/
├── app.py                         # Flask app factory & REST API (/api/generate, /api/refine, /api/metrics)
├── pyproject.toml                 # Pytest configuration
├── requirements.txt               # Python dependencies
├── .env.example                   # Template for OpenAI / Gemini / HuggingFace API keys
├── README.md                      # Setup instructions, prompt template docs & usage
├── src/
│   ├── __init__.py
│   ├── prompts.py                 # Documented prompt templates, tone directives & refinement builders
│   ├── providers.py               # Multi-backend AI clients (OpenAI, Gemini, HuggingFace, Demo)
│   └── utils.py                   # Input validation & word/character/read-time metrics
├── templates/
│   └── index.html                 # Two-column SaaS Content Studio UI
├── static/
│   ├── css/styles.css             # Responsive SaaS styling
│   └── js/app.js                  # Interactive form, markdown preview, edit mode, clipboard & history
├── scripts/
│   └── generate_samples.py        # Script to regenerate sample outputs
├── samples/
│   └── sample_outputs.md          # Sample outputs across 4 diverse topics
├── docs/
│   └── screenshots/               # Demo UI screenshots
└── tests/
    └── test_content_generator.py  # Automated pytest suite
```

---

## Installation & API Key Setup

### 1. Install Dependencies (Python 3.9+)

```bash
cd task3_ai_content_generator
pip install -r requirements.txt
```

### 2. Configure an AI Backend API Key

Copy `.env.example` to `.env` and add **at least one** provider API key:

```bash
cp .env.example .env
```

#### Option A: OpenAI API (GPT-4o / GPT-4)
1. Create an API key at [OpenAI Platform](https://platform.openai.com/api-keys).
2. Add it to `.env` (or export it in your shell):
   ```env
   OPENAI_API_KEY=sk-...
   ```
   Default model: `gpt-4o-mini` (override anytime in the UI's **AI Backend & API Key Settings** drawer, e.g. `gpt-4o`).

#### Option B: Google Gemini API
1. Create an API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Add it to `.env`:
   ```env
   GEMINI_API_KEY=AIza...
   ```
   Default model: `gemini-3.5-flash-lite`.

#### Option C: HuggingFace Inference API
1. Generate a read/inference token at [HuggingFace Tokens](https://huggingface.co/settings/tokens).
2. Add it to `.env`:
   ```env
   HF_TOKEN=hf_...
   ```
   Default model: `meta-llama/Llama-3.1-8B-Instruct`.

> **Note:** You can also paste an API key directly into the UI's **AI Backend & API Key Settings** panel for session-only requests (never written to disk). If no API key is configured, `Auto` mode automatically uses **Offline Demo Mode** so you can still explore the full workflow.

---

## Running the Application

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

---

## Prompt Templates Architecture (`src/prompts.py`)

Every generation request is assembled by `build_generation_prompt(...)` into a `PromptBundle(system_prompt, user_prompt)`:

1. **System Prompt**:
   - **Persona Role**: Tailored to the selected content type (e.g., *senior editorial writer* for Blog Posts, *social media copywriter* for Social Captions, *executive briefing analyst* for Text Summaries).
   - **Tone Directive**: Explicit stylistic guardrails from `TONE_GUIDES` (e.g., *Technical & Analytical* prioritizes mechanisms and trade-offs without fluff).
   - **Quality Rules**: Prevents conversational preamble (`"Here is your blog post:"`) and enforces format adherence.
2. **User Prompt**:
   - Explicit metadata (`Content Type`, `Tone`, `Target Length` word range).
   - Primary `Topic / Input Prompt` plus optional `Target Audience` and `Must-Include Keywords`.
   - **Structural Blueprint**: Numbered formatting checklist per content type.
   - **Regeneration Directive**: When `variation_seed > 0`, instructs the model to take a noticeably fresh angle and opening hook.
3. **Refinement Prompt** (`build_refinement_prompt`):
   - Supplies the current draft alongside the user's refinement instruction while preserving original topic alignment and voice.

---

## Running Automated Tests

```bash
pytest -v
```

---

## Sample Outputs & Demo Screenshots

- See [samples/sample_outputs.md](samples/sample_outputs.md) for 4 complete sample generations across different topics, formats, and tones.
- See `docs/screenshots/` for UI screenshots showing content generation, metrics, and refinement.
