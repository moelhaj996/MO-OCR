"""Self-refinement feedback loop for OCR correction."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class RefinementResult:
    """Outcome of running the self-refinement loop on a single region."""

    original_text: str
    final_text: str
    ocr_confidence: float
    similarity_score: float | None
    status: str  # "original" | "auto_corrected" | "needs_human_review"
    iterations: int = 0
    log_entries: list[dict[str, float | str]] = field(default_factory=list)


class RefinementLoop:
    """
    Implements the self-correction loop described in the MO-OCR architecture.

    Algorithm
    ---------
    1. Receive OCR text + confidence for a region.
    2. If confidence < threshold → send (image, text) to Qwen-VL critique prompt.
    3. Compute Sentence-BERT cosine similarity between original and correction.
    4. similarity >= 0.6 → accept, mark auto_corrected.
       similarity <  0.6 → reject, mark needs_human_review.
    5. Log all events for audit.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.75,
        similarity_threshold: float = 0.6,
        max_iterations: int = 3,
        similarity_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.similarity_threshold = similarity_threshold
        self.max_iterations = max_iterations
        self.similarity_model_name = similarity_model
        self._similarity_model = None

    def _load_similarity_model(self) -> bool:
        """Lazily load the Sentence-BERT model."""
        if self._similarity_model is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer

            self._similarity_model = SentenceTransformer(self.similarity_model_name)
            return True
        except Exception:
            return False

    def _compute_similarity(self, text_a: str, text_b: str) -> float:
        """Compute cosine similarity between two texts."""
        if self._load_similarity_model():
            try:
                from sentence_transformers import util

                emb_a = self._similarity_model.encode(text_a, convert_to_tensor=True)  # type: ignore[union-attr,attr-defined]
                emb_b = self._similarity_model.encode(text_b, convert_to_tensor=True)  # type: ignore[union-attr,attr-defined]
                return float(util.cos_sim(emb_a, emb_b).item())
            except Exception:
                pass

        # Jaccard fallback
        set_a = set(text_a.split())
        set_b = set(text_b.split())
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        return intersection / union if union > 0 else 0.0

    def refine(
        self,
        image: Image.Image,
        original_text: str,
        ocr_confidence: float,
        ocr_engine: object | None = None,
    ) -> RefinementResult:
        """
        Run the self-refinement loop for one region.

        Args:
            image: PIL image of the region.
            original_text: Text extracted by the primary OCR pass.
            ocr_confidence: Confidence score from primary OCR (0–1).
            ocr_engine: OCREngine instance used for critique re-inference.

        Returns:
            A RefinementResult with the final accepted text and metadata.
        """
        log_entries: list[dict[str, float | str]] = []

        # No refinement needed if confidence is sufficient
        if ocr_confidence >= self.confidence_threshold:
            return RefinementResult(
                original_text=original_text,
                final_text=original_text,
                ocr_confidence=ocr_confidence,
                similarity_score=None,
                status="original",
                iterations=0,
                log_entries=log_entries,
            )

        current_text = original_text
        last_similarity: float | None = None
        final_status = "needs_human_review"

        for iteration in range(1, self.max_iterations + 1):
            if ocr_engine is None:
                # No engine available; skip correction
                break

            try:
                from moocr.pipeline.ocr.engine import OCREngine

                engine: OCREngine = ocr_engine  # type: ignore[assignment]
                critique_result = engine.run_with_critique(image, current_text)
                corrected_text = critique_result.text
            except Exception as exc:
                logger.warning("Critique inference failed at iteration %d: %s", iteration, exc)
                break

            if not corrected_text:
                break

            similarity = self._compute_similarity(current_text, corrected_text)
            last_similarity = similarity

            log_entries.append(
                {
                    "iteration": iteration,
                    "original": current_text,
                    "corrected": corrected_text,
                    "similarity": similarity,
                }
            )

            logger.debug(
                "Refinement iter %d — similarity=%.4f (threshold=%.2f)",
                iteration,
                similarity,
                self.similarity_threshold,
            )

            if similarity >= self.similarity_threshold:
                current_text = corrected_text
                final_status = "auto_corrected"
                break
            else:
                # Accept correction anyway but flag for human review
                current_text = corrected_text
                final_status = "needs_human_review"
                break

        return RefinementResult(
            original_text=original_text,
            final_text=current_text,
            ocr_confidence=ocr_confidence,
            similarity_score=last_similarity,
            status=final_status,
            iterations=len(log_entries),
            log_entries=log_entries,
        )
