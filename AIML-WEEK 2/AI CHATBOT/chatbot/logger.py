"""Conversation history logger for PulseDesk AI sessions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SessionLogger:
    """Persists per-session conversation turns to JSONL and human-readable log files."""

    def __init__(self, log_dir: str | Path = "logs", session_id: str | None = None) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.session_id = session_id or f"session_{timestamp}"
        self.jsonl_path = self.log_dir / f"{self.session_id}.jsonl"
        self.text_path = self.log_dir / f"{self.session_id}.log"

    def log_turn(
        self,
        turn_index: int,
        user_message: str,
        bot_reply: str,
        intent: str,
        confidence: float,
        context: str | None,
        entities: dict[str, Any],
        is_fallback: bool = False,
    ) -> dict[str, Any]:
        """Record a single user-bot exchange to both JSONL and text logs."""
        ts = datetime.now(timezone.utc).isoformat()
        entry: dict[str, Any] = {
            "timestamp": ts,
            "session_id": self.session_id,
            "turn": turn_index,
            "user_message": user_message,
            "bot_reply": bot_reply,
            "intent": intent,
            "confidence": round(confidence, 4),
            "context": context,
            "entities": entities,
            "is_fallback": is_fallback,
        }

        with self.jsonl_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(entry, ensure_ascii=False) + "\n")

        with self.text_path.open("a", encoding="utf-8") as fp:
            fp.write(
                f"[{ts}] Turn {turn_index} | intent={intent} "
                f"(conf={confidence:.2%}, ctx={context or 'none'}, fallback={is_fallback})\n"
                f"  USER: {user_message}\n"
                f"  BOT : {bot_reply}\n"
            )
            if entities:
                fp.write(f"  ENTITIES: {json.dumps(entities, ensure_ascii=False)}\n")
            fp.write("\n")

        return entry

    def read_history(self) -> list[dict[str, Any]]:
        """Load all logged turns for the current session from disk."""
        if not self.jsonl_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.jsonl_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
