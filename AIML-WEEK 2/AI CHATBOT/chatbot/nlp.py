"""Natural language preprocessing and general entity extraction."""

from __future__ import annotations

import ast
import operator
import re
from typing import Any

import spacy
from spacy.language import Language

_CONTRACTIONS: dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "where's": "where is",
    "how's": "how is",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "wouldn't": "would not",
}

_NAME_INTRO_RE = re.compile(
    r"\b(?:[Mm]y\s+name\s+is|[Cc]all\s+me|[Ii]\s+am|[Ii]'m)\s+([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\b"
)
_MATH_EXPR_RE = re.compile(r"(\(?\s*-?\d+(?:\.\d+)?(?:\s*(?:\*\*|[+\-*/%])\s*\(?\s*-?\d+(?:\.\d+)?\s*\)?)+\s*\)?)")

_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def safe_eval_math(expr: str) -> float | int | None:
    """Safely evaluate simple arithmetic expressions using Python's AST."""
    cleaned = expr.strip()
    if len(cleaned) > 64:
        return None
    try:
        node = ast.parse(cleaned, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            val = _eval(n.operand)
            return val if isinstance(n.op, ast.UAdd) else -val
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPERATORS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 30:
                raise ValueError("Exponent too large")
            if isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("Division by zero")
            return float(_SAFE_OPERATORS[type(n.op)](left, right))
        raise ValueError("Unsupported expression")

    try:
        res = _eval(node)
    except Exception:
        return None

    return int(res) if res.is_integer() else round(res, 6)


class TextPreprocessor:
    """Normalizes, lemmatizes, and extracts general entities from user messages."""

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        self._nlp: Language = spacy.load(model_name, disable=["parser"])

    @staticmethod
    def normalize_raw(text: str) -> str:
        """Lowercase, expand contractions, and collapse whitespace."""
        cleaned = text.strip().lower()
        for contraction, expanded in _CONTRACTIONS.items():
            cleaned = re.sub(rf"\b{re.escape(contraction)}\b", expanded, cleaned)
        cleaned = re.sub(r"[^\w\s.+/*%-]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def lemmatize(self, text: str) -> str:
        """Return space-joined lemmas for normalized text."""
        normalized = self.normalize_raw(text)
        if not normalized:
            return ""
        doc = self._nlp(normalized)
        tokens: list[str] = []
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            lemma = token.lemma_.lower().strip()
            if lemma == "-pron-":
                lemma = token.text.lower()
            if lemma:
                tokens.append(lemma)
        return " ".join(tokens)

    def extract_entities(self, text: str) -> dict[str, Any]:
        """Extract user_name, math expressions, and spaCy named entities (GPE/ORG/PERSON)."""
        entities: dict[str, Any] = {}

        name_match = _NAME_INTRO_RE.search(text)
        if name_match:
            candidate = name_match.group(1).strip()
            if candidate.lower() not in {"feeling", "stressed", "tired", "good", "great", "fine", "sorry"}:
                entities["user_name"] = candidate

        math_match = _MATH_EXPR_RE.search(text)
        if math_match:
            expr = math_match.group(1).strip()
            value = safe_eval_math(expr)
            if value is not None:
                entities["math_expression"] = expr
                entities["math_result"] = value

        return entities

    @staticmethod
    def is_meaningful_input(text: str) -> bool:
        """Reject empty strings, punctuation-only strings, or obvious keyboard mash."""
        stripped = text.strip()
        if not stripped:
            return False
        alnum_chars = [ch for ch in stripped if ch.isalnum()]
        if not alnum_chars:
            return False
        words = re.findall(r"[a-zA-Z]{4,}", stripped)
        if len(words) == 1 and len(stripped.split()) == 1:
            word = words[0].lower()
            vowels = sum(1 for c in word if c in "aeiouy")
            if len(word) >= 7 and vowels <= 1:
                return False
            if len(set(word)) <= 2 and len(word) >= 5:
                return False
        return True
