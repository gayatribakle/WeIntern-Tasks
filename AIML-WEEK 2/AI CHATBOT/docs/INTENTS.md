# Supported Intents, Triggers, and Commands

**Nova Chat** is configured in [`data/intents.json`](../data/intents.json) with **14 intents** (13 primary general-purpose intents + 1 context-filtered multi-turn follow-up intent), plus contextual memory handlers and fallback support.

---

## 1. Primary Intents

| Intent Tag | Purpose | Context Set | Example Trigger Utterances |
|---|---|---|---|
| `greeting` | Conversation openers & personalized welcome | `general` | `"Hi"`, `"Good morning"`, `"Is anybody around?"`, `"My name is Maya"` |
| `about_bot` | Explains capabilities and supported topics | `general` | `"Who are you?"`, `"What can you do?"`, `"Help"`, `"Menu"` |
| `small_talk_wellbeing` | Casual small talk about how the bot is doing | `small_talk` | `"How are you doing?"`, `"How are things going?"`, `"How's your day?"` |
| `date_time` | Returns the live current local time and date | `date_time` | `"What time is it?"`, `"What is today's date?"`, `"What day is it today?"` |
| `math_calculation` | Safely evaluates arithmetic expressions (`+`, `-`, `*`, `/`, `**`, `%`) | `math` | `"Calculate (45 + 15) * 2"`, `"What is 144 divided by 12?"`, `"Solve 15 + 27"` |
| `jokes` | Shares programming & everyday humor | `jokes` | `"Tell me a joke"`, `"Make me laugh"`, `"Give me a quick pun"` |
| `fun_facts` | Shares science, history, and general trivia facts | `facts` | `"Share a fun fact"`, `"Give me a random fact"`, `"Teach me something new"` |
| `productivity_tips` | Focus, timeboxing, and anti-procrastination habits | `productivity` | `"Give me productivity tips"`, `"How can I focus better?"`, `"Time management advice"` |
| `study_learning` | Active recall, spaced repetition, and study habits | `study` | `"Study tips"`, `"How should I study for an exam?"`, `"How can I learn faster?"` |
| `coding_advice` | Software engineering, clean code, and debugging advice | `coding` | `"Coding advice"`, `"Tips for debugging code"`, `"Best practices for writing clean code"` |
| `feeling_stressed` | Supportive encouragement when feeling overwhelmed | `wellbeing` | `"I am feeling stressed"`, `"I'm overwhelmed today"`, `"Rough day today"` |
| `thanks` | Acknowledgments and gratitude | `general` | `"Thank you"`, `"Thanks a lot"`, `"Appreciate it"`, `"Cheers"` |
| `goodbye` | Ending the session & saving transcript | *(clears context)* | `"Bye"`, `"Goodbye"`, `"See you later"`, `"Quit"` |

---

## 2. Context-Filtered Multi-Turn Follow-Up Intent

| Intent Tag | Required Context (`context_filter`) | Behavior | Example Triggers |
|---|---|---|---|
| `followup_more` | `jokes`, `facts`, `productivity`, `study`, `coding` | Delivers a fresh joke, fact, or deeper topic tip without repeating the previous reply | `"Tell me another"`, `"One more"`, `"Tell me more"`, `"Explain further"` |

---

## 3. Contextual Memory, Math & Fallback

- **Name Memory**: `"My name is Maya"` saves `user_name`; `"What is my name?"` recalls it, and subsequent greetings welcome the user by name.
- **Conversation Recap**: `"What did I ask earlier?"` or `"Summarize our chat"` lists recent turns from the active session.
- **Safe Arithmetic**: Expressions such as `Calculate (45 + 15) * 2` are parsed via Python's AST (`safe_eval_math`) and stored in `math_expression` / `math_result` entities.
- **Fallback + Optional LLM**:
  - In offline/`local` mode (or `hybrid` without an API key), unrecognized or gibberish inputs trigger a helpful `fallback` response while preserving the active topic reminder.
  - When a Language Model API key is connected via **Model** settings (or `.env`), open-ended general questions are answered dynamically across turns with full conversation memory.

---

## 4. CLI Commands & REST API

### CLI Slash Commands (`cli.py`)
| Command | Action |
|---|---|
| `/help` | Show available commands |
| `/intents` | List all 14 intents with context filters and pattern counts |
| `/context` | Show current topic, turn count, and captured entities |
| `/history` | Print the full logged conversation transcript |
| `/mode <hybrid\|llm\|local>` | Switch response mode |
| `/model` | View active LLM provider & readiness |
| `/reset` | Clear context and start a new log file |
| `/quit` / `/exit` | Exit the CLI session |

### REST API Endpoints (`app.py`)
| Method & Path | Description |
|---|---|
| `GET /` | Web Chat UI |
| `POST /api/chat` | Process a message and return reply + NLP/LLM telemetry |
| `GET /api/history?session_id=...` | Fetch persisted JSONL session history |
| `GET /api/context?session_id=...` | Inspect active dialogue context and entities |
| `GET /api/llm/status` | View current mode and LLM provider status |
| `POST /api/llm/config` | Configure `mode`, `provider`, `model`, `api_key`, or `base_url` |
| `POST /api/reset` | Start a fresh session |
| `GET /api/intents` | Return all configured intents and sample triggers |
| `GET /api/health` | Health and readiness check |
