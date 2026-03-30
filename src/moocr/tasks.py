"""Celery task definitions for MO-OCR."""

from __future__ import annotations

import logging

from celery import Celery

from moocr.core.config import settings

logger = logging.getLogger(__name__)

celery_app = Celery(
    "moocr",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
)


@celery_app.task(bind=True, name="moocr.tasks.process_document")
def process_document_task(
    self: object,
    job_id: str,
    filename: str,
    content_type: str,
    enable_ner: bool = True,
    enable_refinement: bool = True,
    language: str = "ara",
) -> dict[str, str]:
    """
    Celery task that runs the full MO-OCR pipeline for a submitted document.

    The file content is retrieved from MinIO using the job_id as the storage key.
    Results are written back to MinIO and the job record updated in the DB.
    """
    from moocr.core.database import _make_session_factory
    from moocr.core.models import Job, JobStatus
    from moocr.pipeline.orchestrator import PipelineOrchestrator
    from moocr.storage.minio_client import upload_bytes

    db = _make_session_factory()()
    try:
        job = db.query(Job).filter(Job.id == job_id).first()
        if not job:
            raise ValueError(f"Job {job_id} not found in database")

        job.status = JobStatus.PROCESSING
        db.commit()

        # Fetch raw file from MinIO
        from minio import Minio

        from moocr.core.config import settings
        from moocr.storage.minio_client import get_minio_client

        client: Minio = get_minio_client()
        response = client.get_object(settings.minio_bucket, job_id)
        content: bytes = response.read()
        response.close()

        # Run pipeline
        orchestrator = PipelineOrchestrator()
        result_json = orchestrator.process(
            job_id=job_id,
            filename=filename,
            content=content,
            content_type=content_type,
            enable_ner=enable_ner,
            enable_refinement=enable_refinement,
            language=language,
        )

        # Store result
        result_key = f"results/{job_id}.json"
        upload_bytes(
            data=result_json.encode("utf-8"),
            object_name=result_key,
            content_type="application/json",
        )

        job.status = JobStatus.COMPLETED
        job.result_key = result_key
        db.commit()

        return {"job_id": job_id, "status": "completed", "result_key": result_key}

    except Exception as exc:
        logger.exception("Pipeline failed for job %s: %s", job_id, exc)
        if job:
            job.status = JobStatus.FAILED
            job.error_message = str(exc)
            db.commit()
        raise
    finally:
        db.close()
