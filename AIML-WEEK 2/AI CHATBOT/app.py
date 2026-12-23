"""Flask web application and REST API for Nova Chat (Generalized AI Chatbot)."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from chatbot.engine import ChatbotEngine
from chatbot.llm import load_env_files

BASE_DIR = Path(__file__).resolve().parent
load_env_files(BASE_DIR)

INTENTS_PATH = BASE_DIR / "data" / "intents.json"
LOG_DIR = BASE_DIR / "logs"

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

# Shared trained NLP pipeline and LLM client across web sessions.
_base_engine = ChatbotEngine(
    intents_path=INTENTS_PATH,
    log_dir=LOG_DIR,
    session_id="web_bootstrap",
    enable_llm_fallback=True,
    mode=os.getenv("CHATBOT_MODE", "hybrid"),
)
_sessions: dict[str, ChatbotEngine] = {}
_SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,48}$")


def _get_or_create_session(session_id: str | None) -> ChatbotEngine:
    if not session_id or not _SAFE_SESSION_ID_RE.match(session_id):
        session_id = f"web_{uuid.uuid4().hex[:10]}"
    if session_id not in _sessions:
        _sessions[session_id] = ChatbotEngine(
            intents_path=INTENTS_PATH,
            log_dir=LOG_DIR,
            session_id=session_id,
            enable_llm_fallback=True,
            mode=_base_engine.mode,
            preprocessor=_base_engine.preprocessor,
            classifier=_base_engine.classifier,
            llm_client=_base_engine.llm,
        )
    return _sessions[session_id]


@app.route("/", methods=["GET"])
def index() -> str:
    """Serve the interactive web chat UI."""
    return render_template("index.html", metadata=_base_engine.metadata)


@app.route("/api/health", methods=["GET"])
def health() -> Any:
    """Health check endpoint."""
    return jsonify(
        {
            "status": "ok",
            "assistant": _base_engine.metadata.get("assistant_name", "Nova Chat"),
            "intents_loaded": len(_base_engine.intents),
            "mode": _base_engine.mode,
            "llm": _base_engine.llm.status(),
        }
    )


@app.route("/api/llm/status", methods=["GET"])
def llm_status() -> Any:
    """Return active LLM provider configuration (without exposing secret keys)."""
    return jsonify({"mode": _base_engine.mode, **_base_engine.llm.status()})


@app.route("/api/llm/config", methods=["POST"])
def llm_config() -> Any:
    """Update chatbot mode and LLM provider settings at runtime."""
    payload = request.get_json(silent=True) or {}
    try:
        if "mode" in payload and payload["mode"] is not None:
            new_mode = _base_engine.set_mode(str(payload["mode"]))
            for sess in _sessions.values():
                sess.set_mode(new_mode)

        status = _base_engine.llm.configure(
            provider=payload.get("provider"),
            model=payload.get("model"),
            api_key=payload.get("api_key"),
            base_url=payload.get("base_url"),
        )
        return jsonify({"mode": _base_engine.mode, **status})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/chat", methods=["POST"])
def chat() -> Any:
    """Process a user chat message and return bot response + NLP/LLM telemetry."""
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    session_id = payload.get("session_id")

    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    engine = _get_or_create_session(session_id)
    result = engine.process_message(message)
    result["context_state"] = engine.context.to_summary()
    result["log_file"] = str(engine.logger.text_path.name)
    result["llm_ready"] = engine.llm.is_ready
    result["llm_error"] = engine.llm.last_error
    return jsonify(result)


@app.route("/api/history", methods=["GET"])
def history() -> Any:
    """Return full conversation history for a session."""
    session_id = request.args.get("session_id")
    engine = _get_or_create_session(session_id)
    return jsonify(
        {
            "session_id": engine.context.session_id,
            "context_state": engine.context.to_summary(),
            "history": engine.logger.read_history(),
            "mode": engine.mode,
            "llm": engine.llm.status(),
        }
    )


@app.route("/api/context", methods=["GET"])
def get_context() -> Any:
    """Return current dialogue context and remembered entities."""
    session_id = request.args.get("session_id")
    engine = _get_or_create_session(session_id)
    return jsonify(engine.context.to_summary())


@app.route("/api/reset", methods=["POST"])
def reset() -> Any:
    """Reset the active conversation session and create a fresh log file."""
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id")
    new_session_id = f"web_{uuid.uuid4().hex[:10]}"

    if session_id and session_id in _sessions:
        _sessions.pop(session_id, None)

    engine = _get_or_create_session(new_session_id)
    return jsonify(
        {
            "status": "reset",
            "session_id": engine.context.session_id,
            "context_state": engine.context.to_summary(),
            "mode": engine.mode,
        }
    )


@app.route("/api/intents", methods=["GET"])
def list_intents() -> Any:
    """Return all configured intents and sample trigger utterances."""
    items = []
    for intent in _base_engine.intents:
        items.append(
            {
                "tag": intent["tag"],
                "description": item_desc(intent),
                "patterns": intent.get("patterns", []),
                "context_filter": intent.get("context_filter", []),
                "context_set": intent.get("context_set"),
            }
        )
    return jsonify({"count": len(items), "intents": items})


def item_desc(intent: dict[str, Any]) -> str:
    return intent.get("description", "")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
