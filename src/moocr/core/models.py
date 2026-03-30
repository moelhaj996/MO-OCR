"""SQLAlchemy ORM models for MO-OCR."""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy import Enum as SAEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship

from moocr.core.database import Base


class JobStatus(StrEnum):
    """Possible statuses for a processing job."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class RefinementStatus(StrEnum):
    """Outcome of the self-refinement loop for a region."""

    ORIGINAL = "original"
    AUTO_CORRECTED = "auto_corrected"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


class Job(Base):
    """Represents an OCR processing job."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[JobStatus] = mapped_column(SAEnum(JobStatus), default=JobStatus.PENDING)
    storage_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    result_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    refinement_logs: Mapped[list["RefinementLog"]] = relationship(
        "RefinementLog", back_populates="job", cascade="all, delete-orphan"
    )


class RefinementLog(Base):
    """Records each self-refinement event for audit and analysis."""

    __tablename__ = "refinement_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(36), ForeignKey("jobs.id"), nullable=False)
    region_index: Mapped[int] = mapped_column(Integer, nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    corrected_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    ocr_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    refinement_status: Mapped[RefinementStatus] = mapped_column(
        SAEnum(RefinementStatus), default=RefinementStatus.ORIGINAL
    )
    iteration: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    job: Mapped["Job"] = relationship("Job", back_populates="refinement_logs")
