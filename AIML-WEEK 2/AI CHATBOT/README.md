# Nova Chat — Generalized AI Chatbot

**Nova Chat** is a general-purpose conversational AI chatbot built in Python. It combines `spaCy` natural language preprocessing, a hybrid `scikit-learn` intent classifier (word + character n-gram TF-IDF, Logistic Regression, and cosine similarity), multi-turn context management, optional **Language Model integration** (**Google Gemini**, **OpenAI / Ollama-compatible**, **Anthropic Claude**), persistent session logging, and both **Flask Web UI** and **CLI** chat interfaces.

---

## Key Features

- **14 General-Purpose Intents** (`data/intents.json`): 13 primary intents (greetings, bot capabilities, small talk, live date/time, safe math calculation, jokes, fun facts, productivity tips, study techniques, coding advice, stress support, thanks, goodbye) plus a context-aware follow-up intent (`followup_more`).
- **Natural Language Processing** (`chatbot/nlp.py`): Contraction expansion, `spaCy` (`en_core_web_sm`) lemmatization, gibberish filtering, name extraction, and safe AST arithmetic evaluation.
- **Context-Aware Multi-Turn Support** (`chatbot/context.py`, `chatbot/engine.py`):
  - Remembers `user_name`, active topic, and recent turns (`"What did I ask earlier?"`).
  - Context-gated `"Tell me another"` / `"Tell me more"` follow-ups avoid repeating prior responses.
- **Fallback & Optional LLM Integration** (`chatbot/llm.py`):
  - Works 100% offline with deterministic intent classification and helpful fallback responses.
  - When a Gemini, OpenAI/Ollama, or Anthropic API key is configured (via `.env` or the Web UI **Model** dialog), answers open-ended general questions naturally across turns.
- **Web UI & CLI**:
  - **Web UI** (`app.py`, `templates/index.html`): Clean chat workspace, quick-reply suggestions, **Session Inspector** (dialogue state, classification scores, captured entities), searchable **Intents** modal, **Model** settings modal, and JSON log export.
  - **CLI** (`cli.py`): Colored terminal chat with `/help`, `/intents`, `/context`, `/history`, `/mode`, `/model`, `/reset`, and `/quit`.
- **Session Logging** (`chatbot/logger.py`): Every turn is saved to `logs/<session_id>.jsonl` and `logs/<session_id>.log`.

---

## Project Structure

```text
AI CHATBOT/
├── app.py                        # Flask web server & REST API
├── cli.py                        # Interactive command-line interface
├── demo.py                       # Non-interactive 11-turn demo runner
├── .env.example                  # Sample environment config for any LLM provider
├── requirements.txt              # Python dependencies
├── chatbot/
│   ├── __init__.py
│   ├── nlp.py                    # spaCy lemmatization, name extraction, safe math AST eval
│   ├── classifier.py             # Hybrid TF-IDF + LogisticRegression + Cosine Similarity
│   ├── llm.py                    # Multi-provider LLM client (Gemini / OpenAI / Anthropic)
│   ├── context.py                # Multi-turn state & entity memory
│   ├── logger.py                 # JSONL & human-readable session logger
│   └── engine.py                 # Core ChatbotEngine & fallback handler
├── data/
│   └── intents.json              # 14 general-purpose intents, utterances & fallbacks
├── templates/
│   └── index.html                # Web chat UI & Session Inspector
├── static/
│   ├── styles.css                # Clean neutral UI styling
│   └── app.js                    # Frontend chat client & modals
├── tests/
│   └── test_chatbot.py           # 27 pytest cases (22+ utterances, context, fallback, LLM, API)
└── docs/
    ├── INTENTS.md                # Intents, triggers, CLI commands & API docs
    ├── SAMPLE_CONVERSATION.md    # Recorded 11-turn demo transcript
    └── screenshots/
        └── web_chat_demo.png     # Live Web UI screenshot
```

---

## Setup & Running

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

2. *(Optional)* **Connect Any Language Model via `.env` or UI**:
   Copy `.env.example` to `.env` (in `AI CHATBOT/`, a parent folder such as `WEEK 2/`, `config/.env`, or pointed to by `ENV_FILE`), and set your provider key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, or `LLM_PROVIDER=ollama` + `LLM_BASE_URL`). You can also configure keys at runtime inside the Web UI via **Model**.

3. **Run the Web Chat UI**:
   ```bash
   python app.py
   ```
   Open **http://127.0.0.1:5000** in your browser.

4. **Run the CLI Chat**:
   ```bash
   python cli.py
   ```

5. **Run Automated Demo & Tests**:
   ```bash
   python demo.py
   python -m pytest -v
   ```
