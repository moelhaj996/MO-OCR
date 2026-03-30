"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from moocr.api.routes import compare, documents
from moocr.api.schemas import HealthResponse
from moocr.core.config import settings

app = FastAPI(
    title="MO-OCR",
    description=(
        "Self-correcting Arabic document intelligence pipeline. "
        "Combines LayoutLMv3, TrOCR, Qwen-VL, and CamelBERT-NER "
        "with an autonomous self-refinement feedback loop."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_PREFIX = "/api/v1"
app.include_router(documents.router, prefix=API_PREFIX)
app.include_router(compare.router, prefix=API_PREFIX)


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check() -> HealthResponse:
    """Return service health status for all downstream dependencies."""
    db_status = "ok"
    redis_status = "ok"
    minio_status = "ok"

    try:
        from sqlalchemy import text

        from moocr.core.database import _make_engine

        with _make_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        db_status = "unavailable"

    try:
        import redis  # type: ignore[import-untyped]

        r = redis.from_url(settings.redis_url, socket_connect_timeout=2)
        r.ping()
    except Exception:
        redis_status = "unavailable"

    try:
        from moocr.storage.minio_client import get_minio_client

        client = get_minio_client()
        client.list_buckets()
    except Exception:
        minio_status = "unavailable"

    return HealthResponse(
        status="ok",
        version="0.1.0",
        database=db_status,
        redis=redis_status,
        minio=minio_status,
    )
