"""Core rule-based chatbot using basic NLP preprocessing, regex, and keyword mapping."""

import random
import re

from intents import FALLBACK_RESPONSES, INTENTS, PATTERN_RULES


class RuleBasedChatbot:
    """Conversational chatbot powered by regex rules and keyword intent mapping."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        # Pre-compile regex rules for efficiency
        self.compiled_rules = [
            (re.compile(pattern, re.IGNORECASE), intent, responses)
            for pattern, intent, responses in PATTERN_RULES
        ]

    @staticmethod
    def preprocess(text):
        """Normalize text: lowercase, strip punctuation, and tokenize words."""
        cleaned = text.lower().strip()
        tokens = re.findall(r"\b[a-z0-9']+\b", cleaned)
        normalized_text = " ".join(tokens)
        return normalized_text, set(tokens)

    def match_pattern_rules(self, raw_text):
        """Check regex pattern rules first so captured groups can personalize replies."""
        for pattern, intent, responses in self.compiled_rules:
            match = pattern.search(raw_text.strip())
            if match:
                template = self.rng.choice(responses)
                reply = template.format(*match.groups())
                return reply, intent
        return None, None

    def match_intent_by_keywords(self, normalized_text, tokens):
        """Score each intent by counting matched keywords (phrases + single words)."""
        best_intent = None
        best_score = 0

        for intent_name, data in INTENTS.items():
            score = 0
            for kw in data["keywords"]:
                if " " in kw:
                    # Multi-word phrase check using word boundaries
                    if re.search(rf"\b{re.escape(kw)}\b", normalized_text):
                        score += 2
                elif kw in tokens:
                    score += 1

            if score > best_score:
                best_score = score
                best_intent = intent_name

        if best_intent is not None:
            reply = self.rng.choice(INTENTS[best_intent]["responses"])
            return reply, best_intent
        return None, None

    def get_response(self, user_input):
        """Return (reply, detected_intent) for the given user message."""
        if not user_input or not user_input.strip():
            return "Please type something so we can chat!", "empty_input"

        # 1. Try regex pattern rules first
        reply, intent = self.match_pattern_rules(user_input)
        if reply is not None:
            return reply, intent

        # 2. Preprocess text and run keyword-based intent recognition
        normalized_text, tokens = self.preprocess(user_input)
        reply, intent = self.match_intent_by_keywords(normalized_text, tokens)
        if reply is not None:
            return reply, intent

        # 3. Fallback when no pattern or keyword matches
        return self.rng.choice(FALLBACK_RESPONSES), "fallback"
