"""Tests for the self-refinement feedback loop."""

from __future__ import annotations

from PIL import Image

from moocr.pipeline.refinement.loop import RefinementLoop, RefinementResult


def _blank_image() -> Image.Image:
    return Image.new("RGB", (100, 50), color=(255, 255, 255))


def test_no_refinement_when_high_confidence() -> None:
    """High-confidence OCR should pass through without refinement."""
    loop = RefinementLoop(confidence_threshold=0.75)
    result = loop.refine(
        image=_blank_image(),
        original_text="مرحبا بالعالم",
        ocr_confidence=0.95,
        ocr_engine=None,
    )
    assert result.status == "original"
    assert result.final_text == "مرحبا بالعالم"
    assert result.iterations == 0
    assert result.similarity_score is None


def test_refinement_triggered_on_low_confidence() -> None:
    """Low confidence should trigger the refinement path."""
    loop = RefinementLoop(confidence_threshold=0.75, max_iterations=1)
    result = loop.refine(
        image=_blank_image(),
        original_text="some text",
        ocr_confidence=0.30,
        ocr_engine=None,  # No engine → stays in needs_human_review
    )
    # Without an OCR engine, loop exits without correction
    assert result.status == "needs_human_review"
    assert result.original_text == "some text"


def test_similarity_above_threshold_auto_corrects() -> None:
    """A mock engine returning similar text should yield auto_corrected status."""

    class MockOCREngine:
        def run_with_critique(self, image: Image.Image, original_text: str) -> object:
            from moocr.pipeline.ocr.engine import OCRResult

            # Return text very similar to original
            return OCRResult(
                text=original_text + " (corrected)",
                confidence=0.9,
                model_used="mock",
            )

    loop = RefinementLoop(
        confidence_threshold=0.75,
        similarity_threshold=0.0,  # Accept any correction
        max_iterations=1,
    )
    result = loop.refine(
        image=_blank_image(),
        original_text="hello world",
        ocr_confidence=0.40,
        ocr_engine=MockOCREngine(),  # type: ignore[arg-type]
    )
    assert result.status == "auto_corrected"
    assert "corrected" in result.final_text


def test_similarity_below_threshold_needs_human_review() -> None:
    """Mock engine returning dissimilar text should yield needs_human_review."""

    class MockOCREngine:
        def run_with_critique(self, image: Image.Image, original_text: str) -> object:
            from moocr.pipeline.ocr.engine import OCRResult

            return OCRResult(text="xyz abc def", confidence=0.9, model_used="mock")

    loop = RefinementLoop(
        confidence_threshold=0.75,
        similarity_threshold=0.99,  # Virtually impossible to reach
        max_iterations=1,
    )
    result = loop.refine(
        image=_blank_image(),
        original_text="مرحبا بالعالم",
        ocr_confidence=0.40,
        ocr_engine=MockOCREngine(),  # type: ignore[arg-type]
    )
    assert result.status == "needs_human_review"


def test_refinement_result_dataclass_defaults() -> None:
    """RefinementResult should initialise with correct defaults."""
    rr = RefinementResult(
        original_text="text",
        final_text="text",
        ocr_confidence=0.8,
        similarity_score=None,
        status="original",
    )
    assert rr.iterations == 0
    assert rr.log_entries == []


def test_jaccard_similarity_fallback() -> None:
    """Similarity fallback should handle empty texts without crashing."""
    loop = RefinementLoop()
    score = loop._compute_similarity("", "")
    assert score == 0.0


def test_jaccard_identical_texts() -> None:
    """Identical texts should score 1.0 under Jaccard fallback."""
    loop = RefinementLoop()
    # Temporarily disable sentence-transformers to force Jaccard
    loop._similarity_model = None
    loop.similarity_model_name = "nonexistent/model"
    score = loop._compute_similarity("hello world", "hello world")
    assert score == 1.0
