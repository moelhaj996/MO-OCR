"""Core configuration for MO-OCR."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # App
    app_name: str = "MO-OCR"
    debug: bool = False
    log_level: str = "INFO"

    # Database
    database_url: str = "postgresql+psycopg2://moocr:moocr@localhost:5432/moocr"

    # Redis / Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # MinIO
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "moocr-documents"
    minio_secure: bool = False

    # ML Models
    layout_model: str = "microsoft/layoutlmv3-base"
    trocr_model: str = "microsoft/trocr-base-printed"
    qwen_model: str = "Qwen/Qwen-VL-Chat"
    ner_model: str = "CAMeL-Lab/bert-base-arabic-camelbert-ca-ner"
    similarity_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Pipeline
    ocr_confidence_threshold: float = 0.75
    similarity_acceptance_threshold: float = 0.6
    max_refinement_iterations: int = 3

    # Storage
    presigned_url_expiry_seconds: int = 3600


settings = Settings()
