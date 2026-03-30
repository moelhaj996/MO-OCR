"""MinIO storage client."""

from __future__ import annotations

from datetime import timedelta

from minio import Minio

from moocr.core.config import settings


def get_minio_client() -> Minio:
    """Return a configured MinIO client."""
    return Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )


def ensure_bucket(client: Minio, bucket: str) -> None:
    """Create the bucket if it does not exist."""
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)


def upload_bytes(
    data: bytes,
    object_name: str,
    content_type: str = "application/octet-stream",
    bucket: str | None = None,
) -> str:
    """
    Upload raw bytes to MinIO and return the object name.

    Args:
        data: File content as bytes.
        object_name: Destination path within the bucket.
        content_type: MIME type of the object.
        bucket: Target bucket (defaults to settings.minio_bucket).

    Returns:
        The object name (storage key).
    """
    import io

    bucket = bucket or settings.minio_bucket
    client = get_minio_client()
    ensure_bucket(client, bucket)

    client.put_object(
        bucket_name=bucket,
        object_name=object_name,
        data=io.BytesIO(data),
        length=len(data),
        content_type=content_type,
    )
    return object_name


def get_presigned_url(
    object_name: str,
    bucket: str | None = None,
    expiry_seconds: int | None = None,
) -> str:
    """
    Generate a presigned download URL for an object.

    Args:
        object_name: Path within the bucket.
        bucket: Source bucket (defaults to settings.minio_bucket).
        expiry_seconds: URL validity in seconds.

    Returns:
        A presigned HTTPS URL string.
    """
    bucket = bucket or settings.minio_bucket
    expiry_seconds = expiry_seconds or settings.presigned_url_expiry_seconds
    client = get_minio_client()

    return str(
        client.presigned_get_object(
            bucket_name=bucket,
            object_name=object_name,
            expires=timedelta(seconds=expiry_seconds),
        )
    )
