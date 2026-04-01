"""
Tests for the FastAPI application.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock

import pytest
from fastapi.testclient import TestClient

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    from main import app

    return TestClient(app)


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    @patch("main.get_document_count")
    def test_health_check_healthy(self, mock_count, client):
        """Test health endpoint returns healthy status."""
        mock_count.return_value = 100

        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["documents_indexed"] == 100

    @patch("main.get_document_count")
    def test_health_check_error(self, mock_count, client):
        """Test health endpoint handles errors gracefully."""
        mock_count.side_effect = Exception("Database connection failed")

        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert "error" in data["status"]
        assert data["documents_indexed"] == 0


class TestAskCompleteEndpoint:
    """Tests for the /ask/complete endpoint."""

    @patch("main.generate")
    @patch("main.retrieve")
    def test_ask_complete_success(
        self, mock_retrieve, mock_generate, client, sample_chunks
    ):
        """Test /ask/complete returns valid response."""
        from retriever import RetrievalResult

        mock_retrieve.return_value = RetrievalResult(
            chunks=sample_chunks, low_confidence=False
        )
        mock_generate.return_value = "Aspirin can cause stomach irritation."

        response = client.post(
            "/ask/complete", json={"question": "What are aspirin side effects?"}
        )

        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert len(data["sources"]) > 0

    @patch("main.retrieve")
    def test_ask_complete_low_confidence(self, mock_retrieve, client):
        """Test /ask/complete handles low confidence results."""
        from retriever import RetrievalResult

        mock_retrieve.return_value = RetrievalResult(chunks=[], low_confidence=True)

        response = client.post("/ask/complete", json={"question": "Unknown topic"})

        assert response.status_code == 200
        data = response.json()
        assert "couldn't find reliable information" in data["answer"].lower()
        assert data["sources"] == []

    def test_ask_complete_empty_question(self, client):
        """Test /ask/complete rejects empty questions."""
        response = client.post("/ask/complete", json={"question": ""})

        assert response.status_code == 400

    def test_ask_complete_whitespace_question(self, client):
        """Test /ask/complete rejects whitespace-only questions."""
        response = client.post("/ask/complete", json={"question": "   "})

        assert response.status_code == 400


class TestAskEndpoint:
    """Tests for the /ask streaming endpoint."""

    @patch("main.retrieve")
    def test_ask_low_confidence_stream(self, mock_retrieve, client):
        """Test /ask streaming handles low confidence results."""
        from retriever import RetrievalResult

        mock_retrieve.return_value = RetrievalResult(chunks=[], low_confidence=True)

        response = client.post("/ask", json={"question": "Unknown topic"})

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

    def test_ask_empty_question(self, client):
        """Test /ask rejects empty questions."""
        response = client.post("/ask", json={"question": ""})

        assert response.status_code == 400
