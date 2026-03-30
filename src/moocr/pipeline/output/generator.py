"""Output generation: assembles the final structured JSON result."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from moocr.api.schemas import (
    DocumentResult,
    EntityResult,
    JobStatusEnum,
    RefinementStatusEnum,
    RegionResult,
)
from moocr.pipeline.nlp.processor import NLPOutput
from moocr.pipeline.refinement.loop import RefinementResult


def build_result(
    job_id: str,
    filename: str,
    refinement_results: list[RefinementResult],
    nlp_output: NLPOutput,
    processing_time: float,
    result_url: str | None = None,
) -> DocumentResult:
    """
    Assemble the final DocumentResult from pipeline outputs.

    Args:
        job_id: Unique job identifier.
        filename: Original uploaded filename.
        refinement_results: Per-region refinement outcomes.
        nlp_output: NER + keyword + summary output.
        processing_time: Total pipeline duration in seconds.
        result_url: Optional presigned URL for downloading the JSON result.

    Returns:
        A fully populated DocumentResult schema instance.
    """
    regions: list[RegionResult] = []
    for i, rr in enumerate(refinement_results):
        status_map = {
            "original": RefinementStatusEnum.ORIGINAL,
            "auto_corrected": RefinementStatusEnum.AUTO_CORRECTED,
            "needs_human_review": RefinementStatusEnum.NEEDS_HUMAN_REVIEW,
        }
        regions.append(
            RegionResult(
                region_index=i,
                region_type="text",
                text=rr.final_text,
                confidence=rr.ocr_confidence,
                refinement_status=status_map.get(rr.status, RefinementStatusEnum.ORIGINAL),
                bounding_box={"x": 0, "y": 0, "w": 0, "h": 0},
            )
        )

    entities: list[EntityResult] = [
        EntityResult(
            text=e.text,
            label=e.label,
            start=e.start,
            end=e.end,
            score=e.score,
        )
        for e in nlp_output.entities
    ]

    return DocumentResult(
        job_id=job_id,
        filename=filename,
        status=JobStatusEnum.COMPLETED,
        regions=regions,
        entities=entities,
        summary=nlp_output.summary,
        keywords=nlp_output.keywords,
        result_url=result_url,
        processing_time_seconds=round(processing_time, 3),
    )


def result_to_json(result: DocumentResult) -> str:
    """Serialise a DocumentResult to a pretty-printed JSON string."""
    data: dict[str, Any] = result.model_dump()
    # Convert enum values to their string representations
    for key, value in data.items():
        if hasattr(value, "value"):
            data[key] = value.value
    # Timestamp
    data["generated_at"] = datetime.utcnow().isoformat() + "Z"
    return json.dumps(data, ensure_ascii=False, indent=2)
