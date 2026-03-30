"""Pydantic schemas for API request/response models."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class JobStatusEnum(StrEnum):
    """Job status values exposed in the API."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class RefinementStatusEnum(StrEnum):
    """Refinement outcome values exposed in the API."""

    ORIGINAL = "original"
    AUTO_CORRECTED = "auto_corrected"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class ProcessDocumentRequest(BaseModel):
    """Optional parameters when submitting a document for processing."""

    language: str = Field(default="ara", description="ISO 639-3 language code")
    enable_ner: bool = Field(default=True, description="Run Named Entity Recognition")
    enable_refinement: bool = Field(default=True, description="Run self-refinement loop")


class CompareRequest(BaseModel):
    """Request body for comparing two OCR outputs."""

    text_a: str = Field(..., description="First OCR text")
    text_b: str = Field(..., description="Second OCR text")


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------


class JobCreatedResponse(BaseModel):
    """Response after successfully submitting a document."""

    job_id: str
    status: JobStatusEnum
    message: str


class JobStatusResponse(BaseModel):
    """Response for job status polling."""

    job_id: str
    status: JobStatusEnum
    created_at: datetime
    updated_at: datetime
    error_message: str | None = None


class RegionResult(BaseModel):
    """OCR result for a single layout region."""

    region_index: int
    region_type: str
    text: str
    confidence: float
    refinement_status: RefinementStatusEnum
    bounding_box: dict[str, int]


class EntityResult(BaseModel):
    """Named entity extracted from text."""

    text: str
    label: str
    start: int
    end: int
    score: float


class DocumentResult(BaseModel):
    """Full result for a processed document."""

    job_id: str
    filename: str
    status: JobStatusEnum
    regions: list[RegionResult]
    entities: list[EntityResult]
    summary: str | None = None
    keywords: list[str]
    result_url: str | None = None
    processing_time_seconds: float | None = None


class CompareResponse(BaseModel):
    """Response for OCR output comparison."""

    similarity_score: float
    recommendation: str
    details: dict[str, float | str]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    database: str
    redis: str
    minio: str
