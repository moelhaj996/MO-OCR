"""Main pipeline orchestrator: coordinates all stages end-to-end."""

from __future__ import annotations

import logging
import time

from PIL import Image

from moocr.core.config import settings
from moocr.pipeline.ingestion.processor import process_upload
from moocr.pipeline.layout.analyzer import LayoutAnalyzer, LayoutRegion
from moocr.pipeline.nlp.processor import NLPOutput, NLPProcessor
from moocr.pipeline.ocr.engine import OCREngine, OCRResult
from moocr.pipeline.output.generator import build_result, result_to_json
from moocr.pipeline.refinement.loop import RefinementLoop, RefinementResult

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """
    Coordinates the full MO-OCR document intelligence pipeline:

    1. Ingestion   — PDF/image → page images
    2. Layout      — detect regions with LayoutLMv3
    3. OCR         — TrOCR / Qwen-VL per region
    4. Refinement  — self-correction loop
    5. NLP         — NER + summarization + keywords
    6. Output      — assemble & serialise result
    """

    def __init__(self) -> None:
        self.layout_analyzer = LayoutAnalyzer(model_name=settings.layout_model)
        self.ocr_engine = OCREngine(
            trocr_model=settings.trocr_model,
            qwen_model=settings.qwen_model,
        )
        self.refinement_loop = RefinementLoop(
            confidence_threshold=settings.ocr_confidence_threshold,
            similarity_threshold=settings.similarity_acceptance_threshold,
            max_iterations=settings.max_refinement_iterations,
        )
        self.nlp_processor = NLPProcessor(ner_model=settings.ner_model)

    def process(
        self,
        job_id: str,
        filename: str,
        content: bytes,
        content_type: str,
        enable_ner: bool = True,
        enable_refinement: bool = True,
        language: str = "ara",
    ) -> str:
        """
        Run the full pipeline on an uploaded file.

        Returns:
            JSON string of the DocumentResult.
        """
        start_time = time.time()
        logger.info("Starting pipeline for job %s (%s)", job_id, filename)

        # Stage 1: Ingestion
        pages: list[Image.Image] = process_upload(content, content_type)
        logger.info("Ingested %d page(s)", len(pages))

        # Stage 2-4: Layout → OCR → Refinement (per page)
        all_refinement_results: list[RefinementResult] = []
        full_text_parts: list[str] = []

        for page_idx, page_image in enumerate(pages):
            logger.info("Processing page %d/%d", page_idx + 1, len(pages))

            regions: list[LayoutRegion] = self.layout_analyzer.analyze(page_image)
            logger.debug("Detected %d region(s) on page %d", len(regions), page_idx + 1)

            for region in regions:
                region_image = region.image_crop or page_image

                # OCR
                ocr_result: OCRResult = self.ocr_engine.run(region_image)
                logger.debug(
                    "Region %d OCR: conf=%.3f model=%s",
                    region.index,
                    ocr_result.confidence,
                    ocr_result.model_used,
                )

                # Self-refinement
                if enable_refinement:
                    rr = self.refinement_loop.refine(
                        image=region_image,
                        original_text=ocr_result.text,
                        ocr_confidence=ocr_result.confidence,
                        ocr_engine=self.ocr_engine,
                    )
                else:
                    rr = RefinementResult(
                        original_text=ocr_result.text,
                        final_text=ocr_result.text,
                        ocr_confidence=ocr_result.confidence,
                        similarity_score=None,
                        status="original",
                    )

                all_refinement_results.append(rr)
                if rr.final_text:
                    full_text_parts.append(rr.final_text)

        # Stage 5: NLP
        full_text = "\n".join(full_text_parts)
        nlp_output: NLPOutput = self.nlp_processor.process(full_text, enable_ner=enable_ner)

        # Stage 6: Output assembly
        elapsed = time.time() - start_time
        result = build_result(
            job_id=job_id,
            filename=filename,
            refinement_results=all_refinement_results,
            nlp_output=nlp_output,
            processing_time=elapsed,
        )

        logger.info("Pipeline completed for job %s in %.2fs", job_id, elapsed)
        return result_to_json(result)
