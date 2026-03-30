"""Pytest configuration and shared fixtures."""

from __future__ import annotations

import os

# Override DB URL before ANY app module is imported
os.environ["DATABASE_URL"] = "sqlite:///./test_moocr.db"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402

TEST_DATABASE_URL = "sqlite:///./test_moocr.db"

test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db() -> Session:
    """Test DB session override."""
    db = TestingSessionLocal()
    try:
        yield db  # type: ignore[misc]
    finally:
        db.close()


@pytest.fixture(autouse=True)
def setup_test_db() -> None:
    """Create tables before every test, tear down after."""
    from moocr.api.main import app
    from moocr.core.database import Base, get_db

    Base.metadata.create_all(bind=test_engine)
    app.dependency_overrides[get_db] = override_get_db
    yield  # type: ignore[misc]
    Base.metadata.drop_all(bind=test_engine)
    app.dependency_overrides.clear()


@pytest.fixture
def client(setup_test_db: None) -> TestClient:
    """FastAPI test client with test DB injected."""
    from moocr.api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def db_session() -> Session:
    """Bare DB session for unit tests."""
    db = TestingSessionLocal()
    try:
        yield db  # type: ignore[misc]
    finally:
        db.close()
