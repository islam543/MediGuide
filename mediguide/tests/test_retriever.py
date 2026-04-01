"""
Tests for the retriever module.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


class TestRetrievalResult:
    """Tests for RetrievalResult dataclass."""

    def test_retrieval_result_creation(self):
        """Test RetrievalResult can be created with required fields."""
        from retriever import RetrievalResult

        result = RetrievalResult(chunks=[], low_confidence=True)
        assert result.chunks == []
        assert result.low_confidence is True

    def test_retrieval_result_with_chunks(self, sample_chunks):
        """Test RetrievalResult with actual chunks."""
        from retriever import RetrievalResult

        result = RetrievalResult(chunks=sample_chunks, low_confidence=False)
        assert len(result.chunks) == 2
        assert result.low_confidence is False


class TestRetrieve:
    """Tests for the retrieve function."""

    @patch("retriever._get_collection")
    @patch("retriever._get_embed_model")
    def test_retrieve_returns_chunks(
        self,
        mock_get_model,
        mock_get_collection,
        mock_embed_model,
        mock_chroma_collection,
    ):
        """Test that retrieve returns chunks from ChromaDB."""
        from retriever import retrieve

        mock_get_model.return_value = mock_embed_model
        mock_get_collection.return_value = mock_chroma_collection
        mock_embed_model.encode.return_value = [[0.1] * 384]

        result = retrieve("What are the side effects of aspirin?")

        assert len(result.chunks) > 0
        assert result.low_confidence is False
        mock_embed_model.encode.assert_called_once()
        mock_chroma_collection.query.assert_called_once()

    @patch("retriever._get_collection")
    @patch("retriever._get_embed_model")
    def test_retrieve_empty_results(
        self, mock_get_model, mock_get_collection, mock_embed_model
    ):
        """Test retrieve handles empty results gracefully."""
        from retriever import retrieve

        mock_get_model.return_value = mock_embed_model
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        mock_get_collection.return_value = mock_collection
        mock_embed_model.encode.return_value = [[0.1] * 384]

        result = retrieve("Unknown query with no matches")

        assert result.chunks == []
        assert result.low_confidence is True

    @patch("retriever._get_collection")
    @patch("retriever._get_embed_model")
    def test_retrieve_low_confidence(
        self, mock_get_model, mock_get_collection, mock_embed_model
    ):
        """Test retrieve flags low confidence when similarity is below threshold."""
        from retriever import retrieve

        mock_get_model.return_value = mock_embed_model
        mock_collection = MagicMock()
        # Distance of 0.8 means similarity of 0.2, below default threshold of 0.35
        mock_collection.query.return_value = {
            "documents": [["Some text"]],
            "metadatas": [[{"source": "test.pdf", "page": 1}]],
            "distances": [[0.8]],
        }
        mock_get_collection.return_value = mock_collection
        mock_embed_model.encode.return_value = [[0.1] * 384]

        result = retrieve("Query with low similarity")

        assert result.low_confidence is True


class TestGetDocumentCount:
    """Tests for get_document_count function."""

    @patch("retriever._get_collection")
    def test_get_document_count(self, mock_get_collection, mock_chroma_collection):
        """Test get_document_count returns collection count."""
        from retriever import get_document_count

        mock_get_collection.return_value = mock_chroma_collection
        mock_chroma_collection.count.return_value = 150

        count = get_document_count()

        assert count == 150
        mock_chroma_collection.count.assert_called_once()
