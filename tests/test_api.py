"""Tests for FastAPI API endpoints."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient


def test_health_check(client: TestClient) -> None:
    """Health endpoint should return 200."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_process_document_invalid_type(client: TestClient) -> None:
    """Should reject unsupported file types with 415."""
    response = client.post(
        "/api/v1/documents/process",
        files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert response.status_code == 415


def test_get_status_not_found(client: TestClient) -> None:
    """Non-existent job should return 404."""
    response = client.get("/api/v1/documents/nonexistent-job-id/status")
    assert response.status_code == 404


def test_get_result_not_found(client: TestClient) -> None:
    """Result for non-existent job should return 404."""
    response = client.get("/api/v1/documents/nonexistent-job-id/result")
    assert response.status_code == 404


def test_compare_endpoint(client: TestClient) -> None:
    """Compare endpoint should return a similarity score."""
    payload = {
        "text_a": "مرحبا بالعالم",
        "text_b": "مرحبا بالعالم",
    }
    response = client.post("/api/v1/documents/compare", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "similarity_score" in data
    assert "recommendation" in data
    assert 0.0 <= data["similarity_score"] <= 1.0


def test_compare_different_texts(client: TestClient) -> None:
    """Very different texts should yield a low similarity score."""
    payload = {
        "text_a": "مرحبا بالعالم",
        "text_b": "This is completely different text in English",
    }
    response = client.post("/api/v1/documents/compare", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["similarity_score"] < 1.0


def test_openapi_schema(client: TestClient) -> None:
    """OpenAPI schema should be accessible."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "MO-OCR"
