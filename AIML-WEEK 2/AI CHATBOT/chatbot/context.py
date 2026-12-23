"""Multi-turn conversation state and slot/entity memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConversationTurn:
    """Represents one completed turn in the active conversation."""

    turn: int
    user_message: str
    bot_reply: str
    intent: str
    confidence: float
    context: str | None
    entities: dict[str, Any]
    is_fallback: bool = False


@dataclass
class ConversationContext:
    """Tracks multi-turn dialogue state, active topic, extracted entities, and history."""

    session_id: str
    active_context: str | None = None
    last_intent: str | None = None
    turn_count: int = 0
    consecutive_fallbacks: int = 0
    user_name: str | None = None
    entities: dict[str, Any] = field(default_factory=dict)
    history: list[ConversationTurn] = field(default_factory=list)

    def update(
        self,
        user_message: str,
        bot_reply: str,
        intent: str,
        confidence: float,
        new_entities: dict[str, Any],
        next_context: str | None = None,
        clear_context: bool = False,
        is_fallback: bool = False,
    ) -> ConversationTurn:
        """Advance conversation state after generating a response."""
        self.turn_count += 1

        if new_entities:
            for key, value in new_entities.items():
                if key == "user_name" and value:
                    self.user_name = str(value)
                self.entities[key] = value

        if is_fallback:
            self.consecutive_fallbacks += 1
        else:
            self.consecutive_fallbacks = 0
            self.last_intent = intent

        if clear_context:
            self.active_context = None
        elif next_context is not None:
            self.active_context = next_context

        record = ConversationTurn(
            turn=self.turn_count,
            user_message=user_message,
            bot_reply=bot_reply,
            intent=intent,
            confidence=round(confidence, 4),
            context=self.active_context,
            entities=dict(new_entities),
            is_fallback=is_fallback,
        )
        self.history.append(record)
        return record

    def to_summary(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the current conversation state."""
        return {
            "session_id": self.session_id,
            "active_context": self.active_context,
            "last_intent": self.last_intent,
            "turn_count": self.turn_count,
            "consecutive_fallbacks": self.consecutive_fallbacks,
            "user_name": self.user_name,
            "entities": dict(self.entities),
        }

    def reset(self, new_session_id: str | None = None) -> None:
        """Clear dialogue state for a fresh conversation."""
        if new_session_id:
            self.session_id = new_session_id
        self.active_context = None
        self.last_intent = None
        self.turn_count = 0
        self.consecutive_fallbacks = 0
        self.user_name = None
        self.entities.clear()
        self.history.clear()
