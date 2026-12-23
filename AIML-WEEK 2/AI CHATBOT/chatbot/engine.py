"""Core generalized chatbot engine orchestrating NLP, context memory, LLM, and logging."""

from __future__ import annotations

import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from chatbot.classifier import IntentClassifier, IntentPrediction
from chatbot.context import ConversationContext
from chatbot.llm import LLMClient
from chatbot.logger import SessionLogger
from chatbot.nlp import TextPreprocessor


_NAME_QUERY_RE = re.compile(
    r"\b(what(?:'s| is) my name|do you know my name|who am i)\b",
    re.IGNORECASE,
)
_HISTORY_QUERY_RE = re.compile(
    r"\b(what did i (?:say|ask) (?:earlier|before|last)|summarize our chat|recap our conversation)\b",
    re.IGNORECASE,
)
_SOCIAL_OR_UTILITY_INTENTS = {"greeting", "thanks", "goodbye", "about_bot", "date_time", "math_calculation"}
_VALID_MODES = {"hybrid", "llm", "local"}

_TOPIC_ELABORATIONS: dict[str, list[str]] = {
    "productivity": [
        "Another helpful method is **eat the frog**: tackle your hardest creative work in the first 60 minutes of your day before meetings or notifications fragment your attention.",
        "Try an **end-of-day shutdown list**: write down tomorrow's top 3 tasks before stopping so you start the next morning with zero decision fatigue.",
    ],
    "study": [
        "**Interleaving** works surprisingly well: instead of practicing one problem type 20 times in a row, mix 2–3 related topics so your brain practices choosing the right method.",
        "**Short sleep + review**: reviewing tough concepts briefly 20 minutes before sleep helps memory consolidation overnight.",
    ],
    "coding": [
        "**Rubber-duck debugging**: explain your code line by line out loud (or in a comment) to spot hidden assumptions immediately.",
        "**Read error tracebacks bottom-up**: start from the final line and exception type, then walk up to the first frame inside your own codebase.",
    ],
}


class ChatbotEngine:
    """Generalized multi-turn AI chatbot with intent classification, optional LLM, and logging."""

    def __init__(
        self,
        intents_path: str | Path = "data/intents.json",
        log_dir: str | Path = "logs",
        session_id: str | None = None,
        confidence_threshold: float = 0.25,
        enable_llm_fallback: bool = True,
        mode: str = "hybrid",
        seed: int | None = None,
        preprocessor: TextPreprocessor | None = None,
        classifier: IntentClassifier | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.intents_path = Path(intents_path)
        self.confidence_threshold = confidence_threshold
        self.enable_llm_fallback = enable_llm_fallback
        self.mode = mode if mode in _VALID_MODES else "hybrid"
        self._rng = random.Random(seed)

        with self.intents_path.open("r", encoding="utf-8") as fp:
            dataset = json.load(fp)

        self.metadata: dict[str, Any] = dataset.get("metadata", {})
        self.intents: list[dict[str, Any]] = dataset.get("intents", [])
        self.intents_by_tag: dict[str, dict[str, Any]] = {
            item["tag"]: item for item in self.intents
        }
        self.fallbacks: list[str] = dataset.get("fallbacks", [])

        self.preprocessor = preprocessor or TextPreprocessor()
        if classifier is not None:
            self.classifier = classifier
        else:
            self.classifier = IntentClassifier(self.preprocessor)
            self.classifier.train(self.intents)

        self.llm = llm_client or LLMClient()
        self.logger = SessionLogger(log_dir=log_dir, session_id=session_id)
        self.context = ConversationContext(session_id=self.logger.session_id)

    def set_mode(self, mode: str) -> str:
        """Switch response mode between hybrid, llm, and local."""
        normalized = mode.strip().lower()
        if normalized not in _VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from: hybrid, llm, local.")
        self.mode = normalized
        return self.mode

    def reset_session(self, new_session_id: str | None = None) -> dict[str, Any]:
        """Start a fresh conversation context and logger file."""
        self.logger = SessionLogger(log_dir=self.logger.log_dir, session_id=new_session_id)
        self.context.reset(new_session_id=self.logger.session_id)
        return self.context.to_summary()

    def process_message(self, user_message: str) -> dict[str, Any]:
        """Process one user message, update context, log turn, and return structured reply."""
        cleaned_input = user_message.strip()
        entities = self.preprocessor.extract_entities(cleaned_input)

        # 1. Reject empty or gibberish inputs cleanly
        if not self.preprocessor.is_meaningful_input(cleaned_input):
            return self._emit_fallback(
                user_message=cleaned_input,
                entities=entities,
                prediction=IntentPrediction("fallback", 0.0, [], 0.0),
                reason="unrecognized_or_gibberish",
            )

        # 2. Check context-aware memory & utility shortcuts (name, chat recap, direct math)
        special = self._handle_contextual_shortcuts(cleaned_input, entities)
        if special is not None:
            return special

        # 3. Predict intent with context-filter reranking
        prediction = self.classifier.predict(
            cleaned_input,
            active_context=self.context.active_context,
        )

        # 4. Use configured LLM for open-ended conversation or when mode=='llm'
        if self.mode != "local" and self.enable_llm_fallback and self.llm.is_ready:
            should_use_llm = self.mode == "llm" or (
                prediction.intent not in _SOCIAL_OR_UTILITY_INTENTS
                and (prediction.confidence < self.confidence_threshold or len(cleaned_input.split()) >= 7)
            )
            if should_use_llm:
                llm_response = self._generate_with_llm(
                    user_message=cleaned_input,
                    entities=entities,
                    prediction=prediction,
                )
                if llm_response is not None:
                    return llm_response

        # 5. Fallback if below threshold
        if prediction.confidence < self.confidence_threshold:
            return self._emit_fallback(
                user_message=cleaned_input,
                entities=entities,
                prediction=prediction,
                reason="low_confidence",
            )

        # 6. Generate contextual intent response
        intent_obj = self.intents_by_tag[prediction.intent]
        reply, quick_replies = self._build_intent_reply(
            intent_tag=prediction.intent,
            intent_obj=intent_obj,
            entities=entities,
        )

        next_context = intent_obj.get("context_set")
        clear_context = bool(intent_obj.get("context_clear", False))
        return self._finalize_turn(
            user_message=cleaned_input,
            reply=reply,
            intent=prediction.intent,
            confidence=prediction.confidence,
            top_candidates=prediction.top_candidates,
            entities=entities,
            next_context=next_context,
            clear_context=clear_context,
            quick_replies=quick_replies,
            is_fallback=False,
            response_source="intent-engine",
        )

    def _generate_with_llm(
        self,
        user_message: str,
        entities: dict[str, Any],
        prediction: IntentPrediction,
    ) -> dict[str, Any] | None:
        merged_entities = {**self.context.entities, **entities}
        chat_history: list[dict[str, str]] = []
        for turn in self.context.history[-6:]:
            chat_history.append({"role": "user", "content": turn.user_message})
            chat_history.append({"role": "assistant", "content": turn.bot_reply})

        llm_reply = self.llm.generate_reply(
            user_message=user_message,
            history=chat_history,
            entities=merged_entities,
            active_context=self.context.active_context,
        )
        if llm_reply is None:
            return None

        source = f"llm:{llm_reply.provider}/{llm_reply.model}"
        if prediction.confidence >= self.confidence_threshold:
            intent_tag = prediction.intent
            intent_obj = self.intents_by_tag[intent_tag]
            next_context = intent_obj.get("context_set")
            clear_context = bool(intent_obj.get("context_clear", False))
            quick_replies = list(intent_obj.get("quick_replies", []))
            conf = prediction.confidence
        else:
            intent_tag = "llm_general"
            next_context = self.context.active_context or "general"
            clear_context = False
            quick_replies = ["Tell me more", "What can you do?"]
            conf = 0.85

        return self._finalize_turn(
            user_message=user_message,
            reply=llm_reply.text,
            intent=intent_tag,
            confidence=conf,
            top_candidates=prediction.top_candidates,
            entities=entities,
            next_context=next_context,
            clear_context=clear_context,
            quick_replies=quick_replies,
            is_fallback=False,
            response_source=source,
        )

    def _handle_contextual_shortcuts(
        self,
        text: str,
        entities: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Handle name memory, conversation recap, and standalone arithmetic."""
        if _NAME_QUERY_RE.search(text):
            if self.context.user_name:
                reply = f"You told me your name is **{self.context.user_name}**!"
            else:
                reply = "You haven't told me your name yet—say something like \"My name is Maya\" and I'll remember it."
            return self._finalize_turn(
                user_message=text,
                reply=reply,
                intent="context_memory_recall",
                confidence=0.98,
                top_candidates=[("context_memory_recall", 0.98)],
                entities=entities,
                next_context=self.context.active_context,
                clear_context=False,
                quick_replies=["Tell me a joke", "Share a fun fact"],
                is_fallback=False,
                response_source="context-memory",
            )

        if "user_name" in entities and len(text.split()) <= 6:
            name = entities["user_name"]
            reply = f"Nice to meet you, **{name}**! What would you like to chat about today?"
            return self._finalize_turn(
                user_message=text,
                reply=reply,
                intent="greeting",
                confidence=0.96,
                top_candidates=[("greeting", 0.96)],
                entities=entities,
                next_context="general",
                clear_context=False,
                quick_replies=["What can you do?", "Tell me a joke", "Share a fun fact"],
                is_fallback=False,
                response_source="context-memory",
            )

        if _HISTORY_QUERY_RE.search(text):
            if not self.context.history:
                reply = "We just got started—you haven't asked any earlier questions yet."
            else:
                recent = [f"- Turn {t.turn}: \"{t.user_message}\" ({t.intent})" for t in self.context.history[-5:]]
                reply = "Here is what we talked about so far:\n" + "\n".join(recent)
            return self._finalize_turn(
                user_message=text,
                reply=reply,
                intent="context_memory_recall",
                confidence=0.95,
                top_candidates=[("context_memory_recall", 0.95)],
                entities=entities,
                next_context=self.context.active_context,
                clear_context=False,
                quick_replies=["Tell me a fun fact", "Productivity tips"],
                is_fallback=False,
                response_source="context-memory",
            )

        if "math_result" in entities:
            expr = entities["math_expression"]
            val = entities["math_result"]
            reply = f"`{expr}` = **{val}**"
            return self._finalize_turn(
                user_message=text,
                reply=reply,
                intent="math_calculation",
                confidence=0.97,
                top_candidates=[("math_calculation", 0.97)],
                entities=entities,
                next_context="math",
                clear_context=False,
                quick_replies=["Calculate (45 + 15) * 2", "What time is it?"],
                is_fallback=False,
                response_source="intent-engine",
            )

        return None

    def _build_intent_reply(
        self,
        intent_tag: str,
        intent_obj: dict[str, Any],
        entities: dict[str, Any],
    ) -> tuple[str, list[str]]:
        quick_replies = list(intent_obj.get("quick_replies", []))

        if intent_tag == "date_time":
            now = datetime.now()
            return (
                f"It is currently **{now.strftime('%I:%M %p')}** on **{now.strftime('%A, %B %d, %Y')}**.",
                quick_replies,
            )

        if intent_tag == "followup_more":
            ctx = self.context.active_context
            if ctx == "jokes":
                choices = self.intents_by_tag["jokes"]["responses"]
                return self._pick_fresh(choices), ["Tell me another", "Share a fun fact"]
            if ctx == "facts":
                choices = self.intents_by_tag["fun_facts"]["responses"]
                return self._pick_fresh(choices), ["Tell me another", "Tell me a joke"]
            if ctx in _TOPIC_ELABORATIONS:
                return self._pick_fresh(_TOPIC_ELABORATIONS[ctx]), ["Tell me more", "Thanks!"]

        base_reply = self._pick_fresh(intent_obj["responses"])
        if intent_tag == "greeting" and self.context.user_name:
            base_reply = f"Welcome back, **{self.context.user_name}**! " + base_reply

        return base_reply, quick_replies

    def _pick_fresh(self, choices: list[str]) -> str:
        """Pick a response avoiding repeating the immediately preceding bot reply when possible."""
        if len(choices) <= 1 or not self.context.history:
            return self._rng.choice(choices)
        last_reply = self.context.history[-1].bot_reply
        fresh = [c for c in choices if c != last_reply]
        return self._rng.choice(fresh or choices)

    def _finalize_turn(
        self,
        user_message: str,
        reply: str,
        intent: str,
        confidence: float,
        top_candidates: list[tuple[str, float]],
        entities: dict[str, Any],
        next_context: str | None,
        clear_context: bool,
        quick_replies: list[str],
        is_fallback: bool,
        response_source: str,
    ) -> dict[str, Any]:
        turn = self.context.update(
            user_message=user_message,
            bot_reply=reply,
            intent=intent,
            confidence=confidence,
            new_entities=entities,
            next_context=next_context,
            clear_context=clear_context,
            is_fallback=is_fallback,
        )
        self.logger.log_turn(
            turn_index=turn.turn,
            user_message=user_message,
            bot_reply=reply,
            intent=intent,
            confidence=confidence,
            context=self.context.active_context,
            entities=entities,
            is_fallback=is_fallback,
        )
        return {
            "reply": reply,
            "intent": intent,
            "confidence": confidence,
            "top_candidates": top_candidates,
            "context": self.context.active_context,
            "entities": entities,
            "quick_replies": quick_replies,
            "is_fallback": is_fallback,
            "response_source": response_source,
            "mode": self.mode,
            "turn": turn.turn,
            "session_id": self.context.session_id,
        }

    def _emit_fallback(
        self,
        user_message: str,
        entities: dict[str, Any],
        prediction: IntentPrediction,
        reason: str,
    ) -> dict[str, Any]:
        idx = self.context.consecutive_fallbacks % len(self.fallbacks)
        reply = self.fallbacks[idx]
        if self.context.active_context and self.context.active_context != "general":
            reply += (
                f"\n\n(Current topic: **{self.context.active_context}** — "
                "you can ask to hear more on this or type `help` to switch topics.)"
            )

        result = self._finalize_turn(
            user_message=user_message,
            reply=reply,
            intent="fallback",
            confidence=prediction.confidence,
            top_candidates=prediction.top_candidates,
            entities=entities,
            next_context=self.context.active_context,
            clear_context=False,
            quick_replies=["What can you do?", "Tell me a joke", "Share a fun fact"],
            is_fallback=True,
            response_source="fallback",
        )
        result["fallback_reason"] = reason
        return result

    def get_supported_intents(self) -> list[dict[str, Any]]:
        """Return metadata for all configured intents."""
        return [
            {
                "tag": item["tag"],
                "description": item.get("description", ""),
                "sample_count": len(item.get("patterns", [])),
                "context_filter": item.get("context_filter", []),
                "context_set": item.get("context_set"),
            }
            for item in self.intents
        ]
