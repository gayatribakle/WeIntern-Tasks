"""Test suite for Nova Chat (22+ diverse general inputs, multi-turn context, fallback, LLM, and API)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from chatbot.engine import ChatbotEngine

INTENTS_PATH = BASE_DIR / "data" / "intents.json"


@pytest.fixture(scope="module")
def shared_engine_parts():
    """Load spaCy + trained classifier once per test module for fast test execution."""
    bootstrap = ChatbotEngine(
        intents_path=INTENTS_PATH,
        log_dir=BASE_DIR / "logs",
        session_id="test_bootstrap",
        mode="local",
        seed=42,
    )
    return bootstrap.preprocessor, bootstrap.classifier


@pytest.fixture()
def engine(tmp_path: Path, shared_engine_parts):
    preprocessor, classifier = shared_engine_parts
    return ChatbotEngine(
        intents_path=INTENTS_PATH,
        log_dir=tmp_path / "logs",
        session_id="test_session",
        mode="local",
        seed=42,
        preprocessor=preprocessor,
        classifier=classifier,
    )


@pytest.mark.parametrize(
    "utterance,expected_intent",
    [
        # 22+ diverse unseen phrasings across all general intents
        ("Heya, good morning!", "greeting"),
        ("Hello, is anybody around?", "greeting"),
        ("What can you help me with?", "about_bot"),
        ("Tell me what features you have", "about_bot"),
        ("How are things going with you?", "small_talk_wellbeing"),
        ("What is today's date and time?", "date_time"),
        ("Can you check what time it is?", "date_time"),
        ("Calculate (45 + 15) * 2", "math_calculation"),
        ("Can you help me solve a math number?", "math_calculation"),
        ("Make me laugh with something funny", "jokes"),
        ("Got any good puns or jokes?", "jokes"),
        ("Teach me an interesting science fact", "fun_facts"),
        ("Give me some random trivia", "fun_facts"),
        ("How do I stop procrastinating and focus?", "productivity_tips"),
        ("Share some time management advice", "productivity_tips"),
        ("What's the best way to study for an exam?", "study_learning"),
        ("How can I remember what I read faster?", "study_learning"),
        ("Any tips for writing cleaner Python code?", "coding_advice"),
        ("How do I debug tricky software bugs?", "coding_advice"),
        ("I'm feeling super overwhelmed and burned out", "feeling_stressed"),
        ("Thanks a bunch, I appreciate it!", "thanks"),
        ("Alright, gotta go, bye!", "goodbye"),
    ],
)
def test_diverse_intent_recognition(engine: ChatbotEngine, utterance: str, expected_intent: str):
    """Verify accurate classification across 22 diverse general user queries."""
    res = engine.process_message(utterance)
    assert res["intent"] == expected_intent, (
        f"For '{utterance}', expected {expected_intent}, got {res['intent']} "
        f"(conf={res['confidence']}, candidates={res['top_candidates']})"
    )
    assert not res["is_fallback"]
    assert res["confidence"] >= 0.25


def test_multiturn_context_memory_and_followups(engine: ChatbotEngine):
    """Test name recall, context-filtered follow-ups, math, and chat recap."""
    r1 = engine.process_message("My name is Maya")
    assert r1["entities"]["user_name"] == "Maya"
    assert "Maya" in r1["reply"]

    r2 = engine.process_message("What is my name?")
    assert "Maya" in r2["reply"]

    r3 = engine.process_message("Tell me a joke")
    assert r3["intent"] == "jokes"
    assert r3["context"] == "jokes"

    r4 = engine.process_message("Tell me another")
    assert r4["intent"] == "followup_more"
    assert r4["reply"] != r3["reply"]

    r5 = engine.process_message("Give me productivity tips")
    assert r5["intent"] == "productivity_tips"
    assert r5["context"] == "productivity"

    r6 = engine.process_message("Tell me more")
    assert r6["intent"] == "followup_more"
    assert any(term in r6["reply"].lower() for term in ("frog", "shutdown"))

    r7 = engine.process_message("What did I ask earlier?")
    assert "Tell me a joke" in r7["reply"]

    r8 = engine.process_message("Calculate (45 + 15) * 2")
    assert r8["entities"]["math_result"] == 120
    assert "120" in r8["reply"]


def test_fallback_for_unknown_and_gibberish(engine: ChatbotEngine):
    """Verify fallback handler triggers on gibberish and unknown offline queries."""
    r1 = engine.process_message("asdfghjkl")
    assert r1["is_fallback"] is True
    assert r1["intent"] == "fallback"

    r2 = engine.process_message("What is the weather forecast in Tokyo tomorrow?")
    assert r2["is_fallback"] is True
    assert r2["intent"] == "fallback"

    # Out-of-vocabulary query even while inside an active topic context must still fall back
    engine.process_message("Tell me a joke")
    r3 = engine.process_message("What is the weather in Tokyo?")
    assert r3["is_fallback"] is True
    assert r3["intent"] == "fallback"


def test_session_logging_persisted(engine: ChatbotEngine):
    """Verify both JSONL and readable .log session transcripts are written."""
    engine.process_message("Hello!")
    engine.process_message("What time is it?")

    history = engine.logger.read_history()
    assert len(history) == 2
    assert history[0]["intent"] == "greeting"
    assert history[1]["intent"] == "date_time"
    assert engine.logger.text_path.exists()
    assert engine.logger.jsonl_path.exists()


def test_general_llm_integration_and_resilience(tmp_path: Path, shared_engine_parts):
    """Verify open-ended multi-turn LLM synthesis and graceful fallback on API errors."""
    from chatbot.llm import LLMClient, LLMReply

    preprocessor, classifier = shared_engine_parts

    class StubLLMClient(LLMClient):
        def __init__(self):
            super().__init__()
            self.calls = []
            self.should_fail = False

        @property
        def is_ready(self) -> bool:
            return True

        def generate_reply(self, user_message, history, entities, active_context):
            self.calls.append(
                {
                    "user_message": user_message,
                    "history_len": len(history),
                    "entities": entities,
                }
            )
            if self.should_fail:
                self.last_error = "Simulated timeout"
                return None
            return LLMReply(
                text="Recursion is when a function calls itself with a smaller subproblem until a base case stops it.",
                provider="gemini",
                model="gemini-2.5-flash",
            )

    stub_llm = StubLLMClient()
    llm_engine = ChatbotEngine(
        intents_path=INTENTS_PATH,
        log_dir=tmp_path / "logs",
        session_id="llm_test",
        mode="hybrid",
        preprocessor=preprocessor,
        classifier=classifier,
        llm_client=stub_llm,
    )

    llm_engine.process_message("My name is Maya")
    r2 = llm_engine.process_message("Explain recursion in simple terms")
    assert r2["response_source"] == "llm:gemini/gemini-2.5-flash"
    assert r2["intent"] == "llm_general"
    assert "base case" in r2["reply"]
    assert stub_llm.calls[-1]["entities"]["user_name"] == "Maya"
    assert stub_llm.calls[-1]["history_len"] >= 2

    # Simulated API failure falls back gracefully to local intent engine
    stub_llm.should_fail = True
    r3 = llm_engine.process_message("Tell me a joke")
    assert r3["intent"] == "jokes"
    assert r3["response_source"] == "intent-engine"


def test_flask_api_endpoints():
    """Smoke-test all Flask REST endpoints using Flask's test client."""
    from app import app

    client = app.test_client()

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    intents = client.get("/api/intents")
    assert intents.status_code == 200
    assert intents.get_json()["count"] >= 10

    chat1 = client.post("/api/chat", json={"message": "Tell me a joke", "session_id": "api_test_1"})
    assert chat1.status_code == 200
    assert chat1.get_json()["intent"] == "jokes"

    hist = client.get("/api/history?session_id=api_test_1")
    assert hist.status_code == 200
    assert len(hist.get_json()["history"]) >= 1

    reset = client.post("/api/reset", json={"session_id": "api_test_1"})
    assert reset.status_code == 200
    assert reset.get_json()["status"] == "reset"

    llm_status = client.get("/api/llm/status")
    assert llm_status.status_code == 200
    assert "api_key" not in llm_status.get_json()

    llm_cfg = client.post(
        "/api/llm/config",
        json={"mode": "hybrid", "provider": "openai", "model": "gpt-4o-mini"},
    )
    assert llm_cfg.status_code == 200
    assert llm_cfg.get_json()["provider"] == "openai"
    client.post("/api/llm/config", json={"mode": "hybrid", "provider": "gemini", "model": "gemini-2.5-flash"})


def test_flexible_env_loading_and_universal_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify .env discovery from config/.env or ENV_FILE and universal provider presets."""
    from chatbot.llm import LLMClient

    for var in (
        "ENV_FILE",
        "LLM_PROVIDER",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Load .env placed in a config/ subfolder (or parent folder)
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / ".env").write_text(
        "LLM_PROVIDER=groq\nGROQ_API_KEY=test-groq-key\n",
        encoding="utf-8",
    )
    client = LLMClient(base_dir=tmp_path)
    assert client.config.provider == "openai"
    assert client.config.api_key == "test-groq-key"
    assert "groq.com" in (client.config.base_url or "")
    assert client.is_ready is True

    # 2. Load Ollama preset via ENV_FILE without an API key
    for var in ("LLM_PROVIDER", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    custom_env = tmp_path / "custom.env"
    custom_env.write_text("LLM_PROVIDER=ollama\n", encoding="utf-8")
    monkeypatch.setenv("ENV_FILE", str(custom_env))

    ollama_client = LLMClient(base_dir=tmp_path / "empty_root")
    assert ollama_client.config.provider == "openai"
    assert "11434" in (ollama_client.config.base_url or "")
    assert ollama_client.is_ready is True
