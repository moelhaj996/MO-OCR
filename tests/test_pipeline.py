"""Tests for the document processing pipeline."""

from __future__ import annotations

import io

from PIL import Image

from moocr.pipeline.ingestion.processor import load_image, process_upload
from moocr.pipeline.layout.analyzer import LayoutAnalyzer, LayoutRegion
from moocr.pipeline.nlp.processor import NLPOutput
from moocr.pipeline.ocr.engine import OCREngine, OCRResult
from moocr.pipeline.output.generator import build_result


def _make_test_image(width: int = 200, height: int = 100) -> Image.Image:
    """Create a simple white test image."""
    return Image.new("RGB", (width, height), color=(255, 255, 255))


def _image_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


def test_load_image_from_bytes() -> None:
    """load_image should accept raw PNG bytes."""
    img = _make_test_image()
    raw = _image_to_bytes(img)
    loaded = load_image(raw)
    assert loaded.mode == "RGB"
    assert loaded.size == (200, 100)


def test_process_upload_png() -> None:
    """process_upload should return a single-element list for PNG input."""
    img = _make_test_image()
    raw = _image_to_bytes(img)
    pages = process_upload(raw, "image/png")
    assert len(pages) == 1
    assert pages[0].mode == "RGB"


def test_process_upload_jpeg() -> None:
    """process_upload should handle JPEG content type."""
    img = _make_test_image()
    raw = _image_to_bytes(img, fmt="JPEG")
    pages = process_upload(raw, "image/jpeg")
    assert len(pages) == 1


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def test_layout_analyzer_fallback() -> None:
    """LayoutAnalyzer should return at least one region even without the model."""
    analyzer = LayoutAnalyzer(model_name="nonexistent/model")
    img = _make_test_image()
    regions = analyzer.analyze(img)
    assert len(regions) >= 1
    assert all(isinstance(r, LayoutRegion) for r in regions)


def test_layout_region_has_bounding_box() -> None:
    """Every region must contain a bounding box dict."""
    analyzer = LayoutAnalyzer(model_name="nonexistent/model")
    img = _make_test_image()
    regions = analyzer.analyze(img)
    for region in regions:
        assert "x" in region.bounding_box
        assert "y" in region.bounding_box
        assert "w" in region.bounding_box
        assert "h" in region.bounding_box


# ---------------------------------------------------------------------------
# OCR Engine
# ---------------------------------------------------------------------------


def test_ocr_engine_fallback() -> None:
    """OCREngine should return an OCRResult even when models are unavailable."""
    engine = OCREngine(
        trocr_model="nonexistent/trocr",
        qwen_model="nonexistent/qwen",
    )
    img = _make_test_image()
    result = engine.run(img)
    assert isinstance(result, OCRResult)
    assert isinstance(result.text, str)
    assert isinstance(result.confidence, float)
    assert 0.0 <= result.confidence <= 1.0


# ---------------------------------------------------------------------------
# Output Generator
# ---------------------------------------------------------------------------


def test_build_result_empty() -> None:
    """build_result should handle empty refinement results gracefully."""

    nlp = NLPOutput(entities=[], summary=None, keywords=[])
    result = build_result(
        job_id="test-job-001",
        filename="test.pdf",
        refinement_results=[],
        nlp_output=nlp,
        processing_time=0.1,
    )
    assert result.job_id == "test-job-001"
    assert result.filename == "test.pdf"
    assert result.regions == []
    assert result.entities == []


def test_build_result_with_regions() -> None:
    """build_result should map refinement results to RegionResult objects."""
    from moocr.pipeline.refinement.loop import RefinementResult

    rr = RefinementResult(
        original_text="original",
        final_text="corrected",
        ocr_confidence=0.5,
        similarity_score=0.85,
        status="auto_corrected",
    )
    nlp = NLPOutput(entities=[], summary="Summary text", keywords=["keyword1"])
    result = build_result(
        job_id="test-job-002",
        filename="test.png",
        refinement_results=[rr],
        nlp_output=nlp,
        processing_time=1.23,
    )
    assert len(result.regions) == 1
    assert result.regions[0].text == "corrected"
    assert result.regions[0].confidence == 0.5
    assert result.summary == "Summary text"
    assert "keyword1" in result.keywords
    assert result.processing_time_seconds == 1.23
