"""SQLAlchemy database setup."""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""

    pass


def _make_engine():  # type: ignore[no-untyped-def]
    """Create engine lazily so tests can override DATABASE_URL via env."""
    import os

    url = os.environ.get(
        "DATABASE_URL",
        "postgresql+psycopg2://moocr:moocr@localhost:5432/moocr",
    )
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_size"] = 10
        kwargs["max_overflow"] = 20
    return create_engine(url, **kwargs)


def _make_session_factory():  # type: ignore[no-untyped-def]
    return sessionmaker(autocommit=False, autoflush=False, bind=_make_engine())


def get_db() -> Generator[Session, None, None]:
    """Dependency that provides a database session."""
    SessionLocal = _make_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Initialize database tables."""
    from moocr.core import models  # noqa: F401

    engine = _make_engine()
    Base.metadata.create_all(bind=engine)
