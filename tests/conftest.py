"""Pytest configuration and shared fixtures."""

from __future__ import annotations

import os

# Set test database URL BEFORE any app imports
os.environ["DATABASE_URL"] = "sqlite:///./test.db"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from moocr.api.main import app
from moocr.core.database import Base, get_db

# Use SQLite for tests
TEST_DATABASE_URL = "sqlite:///./test.db"

engine = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db() -> Session:
    """Override dependency to use test DB."""
    db = TestingSessionLocal()
    try:
        yield db  # type: ignore[misc]
    finally:
        db.close()


@pytest.fixture(autouse=True)
def setup_test_db() -> None:
    """Create all tables before each test and drop after."""
    Base.metadata.create_all(bind=engine)
    app.dependency_overrides[get_db] = override_get_db
    yield  # type: ignore[misc]
    Base.metadata.drop_all(bind=engine)
    app.dependency_overrides.clear()


@pytest.fixture
def db_session() -> Session:
    """Provide a test database session."""
    db = TestingSessionLocal()
    try:
        yield db  # type: ignore[misc]
    finally:
        db.close()


@pytest.fixture
def client(setup_test_db: None) -> TestClient:
    """Provide a FastAPI test client with the test DB injected."""
    with TestClient(app) as c:
        yield c
