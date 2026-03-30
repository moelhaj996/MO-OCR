"""Document processing routes."""

import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from moocr.api.schemas import (
    DocumentResult,
    JobCreatedResponse,
    JobStatusEnum,
    JobStatusResponse,
    ProcessDocumentRequest,
    RefinementStatusEnum,
    RegionResult,
)
from moocr.core.database import get_db
from moocr.core.models import Job, JobStatus

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/process",
    response_model=JobCreatedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a document for OCR processing",
)
async def process_document(
    file: UploadFile = File(...),
    params: ProcessDocumentRequest = Depends(),
    db: Session = Depends(get_db),
) -> JobCreatedResponse:
    """
    Accept a PDF or image file and queue it for OCR + NLP processing.

    Returns a job ID that can be polled for status and results.
    """
    allowed_types = {
        "application/pdf",
        "image/png",
        "image/jpeg",
        "image/tiff",
        "image/webp",
    }
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type: {file.content_type}",
        )

    job_id = str(uuid.uuid4())
    job = Job(
        id=job_id,
        filename=file.filename or "unknown",
    )
    job.status = JobStatus.PENDING
    db.add(job)
    db.commit()

    # Queue Celery task (import here to avoid circular deps at module load)
    try:
        from moocr.tasks import process_document_task

        process_document_task.delay(
            job_id=job_id,
            filename=file.filename or "unknown",
            content_type=file.content_type,
            enable_ner=params.enable_ner,
            enable_refinement=params.enable_refinement,
            language=params.language,
        )
    except Exception as exc:
        job.status = JobStatus.FAILED
        job.error_message = str(exc)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to enqueue processing task",
        ) from exc

    return JobCreatedResponse(
        job_id=job_id,
        status=JobStatusEnum.PENDING,
        message="Document queued for processing",
    )


@router.get(
    "/{job_id}/status",
    response_model=JobStatusResponse,
    summary="Poll job status",
)
async def get_job_status(
    job_id: str,
    db: Session = Depends(get_db),
) -> JobStatusResponse:
    """Return the current status of a processing job."""
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    return JobStatusResponse(
        job_id=job.id,
        status=JobStatusEnum(job.status.value),
        created_at=job.created_at,
        updated_at=job.updated_at,
        error_message=job.error_message,
    )


@router.get(
    "/{job_id}/result",
    response_model=DocumentResult,
    summary="Retrieve job results",
)
async def get_job_result(
    job_id: str,
    db: Session = Depends(get_db),
) -> DocumentResult:
    """Return the full OCR + NLP result for a completed job."""
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    if job.status == JobStatus.PENDING or job.status == JobStatus.PROCESSING:
        raise HTTPException(
            status_code=status.HTTP_202_ACCEPTED,
            detail=f"Job is still {job.status.value}",
        )

    if job.status == JobStatus.FAILED:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=job.error_message or "Job failed",
        )

    # Build region results from refinement logs
    regions: list[RegionResult] = []
    for log in job.refinement_logs:
        regions.append(
            RegionResult(
                region_index=log.region_index,
                region_type="text",
                text=log.corrected_text or log.original_text,
                confidence=log.ocr_confidence,
                refinement_status=RefinementStatusEnum(log.refinement_status.value),
                bounding_box={"x": 0, "y": 0, "w": 0, "h": 0},
            )
        )

    return DocumentResult(
        job_id=job.id,
        filename=job.filename,
        status=JobStatusEnum(job.status.value),
        regions=regions,
        entities=[],
        keywords=[],
        result_url=None,
        processing_time_seconds=None,
    )
