"""NLP processing: Arabic NER, summarization, and keyword extraction."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Entity:
    """A named entity extracted from text."""

    text: str
    label: str
    start: int
    end: int
    score: float


@dataclass
class NLPOutput:
    """Aggregated NLP analysis result."""

    entities: list[Entity]
    summary: str | None
    keywords: list[str]


class NLPProcessor:
    """
    Runs Arabic NER and optional summarization on extracted OCR text.

    Models
    ------
    - NER: CAMeL-Lab/bert-base-arabic-camelbert-ca-ner
    - Summarization: lightweight keyword extraction as fallback
    """

    def __init__(
        self,
        ner_model: str = "CAMeL-Lab/bert-base-arabic-camelbert-ca-ner",
        max_summary_length: int = 150,
    ) -> None:
        self.ner_model = ner_model
        self.max_summary_length = max_summary_length
        self._ner_pipeline = None

    def _load_ner(self) -> bool:
        """Lazily load the NER pipeline."""
        if self._ner_pipeline is not None:
            return True
        try:
            from transformers import pipeline

            self._ner_pipeline = pipeline(
                "token-classification",
                model=self.ner_model,
                aggregation_strategy="simple",
            )
            return True
        except Exception:
            return False

    def extract_entities(self, text: str) -> list[Entity]:
        """Run NER on Arabic text and return a list of entities."""
        if not text.strip():
            return []

        if not self._load_ner():
            logger.warning("NER model unavailable; skipping entity extraction")
            return []

        try:
            raw = self._ner_pipeline(text)  # type: ignore[call-arg,misc]
            entities: list[Entity] = []
            for item in raw:
                entities.append(
                    Entity(
                        text=item.get("word", ""),
                        label=item.get("entity_group", ""),
                        start=item.get("start", 0),
                        end=item.get("end", 0),
                        score=float(item.get("score", 0.0)),
                    )
                )
            return entities
        except Exception as exc:
            logger.warning("NER inference failed: %s", exc)
            return []

    def extract_keywords(self, text: str, top_n: int = 10) -> list[str]:
        """
        Extract keywords using TF-IDF-style frequency analysis.

        Falls back to simple word frequency when scikit-learn is unavailable.
        """
        if not text.strip():
            return []

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer(max_features=top_n, stop_words=None)
            vectorizer.fit([text])
            return list(vectorizer.get_feature_names_out())
        except Exception:
            pass

        # Simple frequency fallback
        words = [w.strip(".,،؟!") for w in text.split() if len(w) > 3]
        freq: dict[str, int] = {}
        for word in words:
            freq[word] = freq.get(word, 0) + 1
        sorted_words = sorted(freq, key=lambda k: freq[k], reverse=True)
        return sorted_words[:top_n]

    def summarize(self, text: str) -> str | None:
        """
        Generate a brief summary of the text.

        Returns the first N characters as an extractive summary when a
        generative model is not available.
        """
        if not text.strip():
            return None

        sentences = [s.strip() for s in text.replace(".", ".\n").split("\n") if s.strip()]
        if not sentences:
            return None

        summary_sentences = sentences[: min(3, len(sentences))]
        return " ".join(summary_sentences)[: self.max_summary_length]

    def process(self, text: str, enable_ner: bool = True) -> NLPOutput:
        """Run the full NLP pipeline on extracted OCR text."""
        entities = self.extract_entities(text) if enable_ner else []
        keywords = self.extract_keywords(text)
        summary = self.summarize(text)

        return NLPOutput(entities=entities, summary=summary, keywords=keywords)
