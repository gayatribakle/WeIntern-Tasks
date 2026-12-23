"""Hybrid TF-IDF + LogisticRegression + Cosine Similarity intent classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from chatbot.nlp import TextPreprocessor

# Keep short conversational words like 'no', 'not', 'who', 'what', 'how' out of stopword penalty
# only when evaluating domain content coverage.
_FUNCTION_WORDS = set(ENGLISH_STOP_WORDS) | {"please", "want", "need", "like"}


@dataclass
class IntentPrediction:
    """Result returned by the intent classifier for a single user query."""

    intent: str
    confidence: float
    top_candidates: list[tuple[str, float]]
    raw_score: float


class IntentClassifier:
    """Trains on intent utterances and predicts intents with context-aware reranking."""

    def __init__(self, preprocessor: TextPreprocessor) -> None:
        self.preprocessor = preprocessor
        self._word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        self._char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
        )
        self._classifier = LogisticRegression(
            C=4.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        self._intents_by_tag: dict[str, dict[str, Any]] = {}
        self._pattern_tags: list[str] = []
        self._pattern_word_matrix: Any = None
        self._pattern_char_matrix: Any = None
        self._classes: list[str] = []
        self._content_vocab: set[str] = set()

    def train(self, intents: list[dict[str, Any]]) -> None:
        """Fit TF-IDF vectorizers and LogisticRegression on the intents dataset."""
        self._intents_by_tag = {item["tag"]: item for item in intents}

        lemma_corpus: list[str] = []
        norm_corpus: list[str] = []
        labels: list[str] = []
        content_vocab: set[str] = set()

        for intent in intents:
            tag = intent["tag"]
            for pattern in intent.get("patterns", []):
                norm = self.preprocessor.normalize_raw(pattern)
                lemma = self.preprocessor.lemmatize(pattern) or norm
                if not norm:
                    continue
                norm_corpus.append(norm)
                lemma_corpus.append(lemma)
                labels.append(tag)
                for tok in lemma.split():
                    if tok not in _FUNCTION_WORDS and len(tok) > 1:
                        content_vocab.add(tok)

        if not labels:
            raise ValueError("Cannot train IntentClassifier on an empty pattern set.")

        self._content_vocab = content_vocab
        self._pattern_tags = labels
        self._pattern_word_matrix = self._word_vectorizer.fit_transform(lemma_corpus)
        self._pattern_char_matrix = self._char_vectorizer.fit_transform(norm_corpus)

        combined_features = np.hstack(
            [self._pattern_word_matrix.toarray(), self._pattern_char_matrix.toarray()]
        )
        self._classifier.fit(combined_features, labels)
        self._classes = list(self._classifier.classes_)

    def _compute_vocab_coverage(self, lemma: str) -> float:
        """Measure fraction of content words in query present in the domain vocabulary."""
        content_tokens = [
            tok for tok in lemma.split() if tok not in _FUNCTION_WORDS and len(tok) > 1
        ]
        if not content_tokens:
            return 1.0
        hits = sum(1 for tok in content_tokens if tok in self._content_vocab)
        return hits / len(content_tokens)

    def predict(
        self,
        text: str,
        active_context: str | None = None,
    ) -> IntentPrediction:
        """Predict the most likely intent given text and active dialogue context."""
        norm = self.preprocessor.normalize_raw(text)
        lemma = self.preprocessor.lemmatize(text) or norm

        if not norm:
            return IntentPrediction(
                intent="fallback",
                confidence=0.0,
                top_candidates=[],
                raw_score=0.0,
            )

        q_word = self._word_vectorizer.transform([lemma])
        q_char = self._char_vectorizer.transform([norm])
        q_combined = np.hstack([q_word.toarray(), q_char.toarray()])

        lr_probs = self._classifier.predict_proba(q_combined)[0]
        word_sims = cosine_similarity(q_word, self._pattern_word_matrix)[0]
        char_sims = cosine_similarity(q_char, self._pattern_char_matrix)[0]
        pattern_sims = 0.65 * word_sims + 0.35 * char_sims

        coverage = self._compute_vocab_coverage(lemma)
        # Penalize out-of-domain queries whose content words do not exist in domain vocabulary.
        coverage_scale = 0.30 + 0.70 * coverage

        scores: dict[str, float] = {}
        for idx, tag in enumerate(self._classes):
            tag_indices = [i for i, t in enumerate(self._pattern_tags) if t == tag]
            best_sim = float(np.max(pattern_sims[tag_indices])) if tag_indices else 0.0
            blended = (0.50 * float(lr_probs[idx]) + 0.50 * best_sim) * coverage_scale

            intent_meta = self._intents_by_tag.get(tag, {})
            ctx_filter = intent_meta.get("context_filter")
            if ctx_filter:
                if active_context in ctx_filter:
                    # Only boost context-gated follow-up intents when the utterance shares domain content.
                    if coverage > 0.0 and blended >= 0.15:
                        blended = min(1.0, blended + 0.16)
                else:
                    blended *= 0.30

            scores[tag] = blended

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_tag, best_score = ranked[0]
        return IntentPrediction(
            intent=best_tag,
            confidence=round(best_score, 4),
            top_candidates=[(t, round(s, 4)) for t, s in ranked[:3]],
            raw_score=round(best_score, 4),
        )
