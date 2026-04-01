"""
Tests for the ingest module.
"""

import sys
from pathlib import Path

import pytest

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


class TestEstimateTokens:
    """Tests for the estimate_tokens function."""

    def test_estimate_tokens_basic(self):
        """Test token estimation for basic text."""
        from ingest import estimate_tokens

        text = "This is a simple test sentence."
        tokens = estimate_tokens(text)

        # 6 words * 1.3 ≈ 7-8 tokens
        assert tokens > 0
        assert tokens < 20

    def test_estimate_tokens_empty(self):
        """Test token estimation for empty string."""
        from ingest import estimate_tokens

        tokens = estimate_tokens("")

        assert tokens == 0

    def test_estimate_tokens_long_text(self):
        """Test token estimation for longer text."""
        from ingest import estimate_tokens

        text = " ".join(["word"] * 100)
        tokens = estimate_tokens(text)

        # 100 words * 1.3 = 130 tokens
        assert tokens == 130


class TestChunkText:
    """Tests for the chunk_text function."""

    def test_chunk_text_basic(self, sample_pdf_text):
        """Test chunking basic text."""
        from ingest import chunk_text

        chunks = chunk_text(sample_pdf_text, "test.pdf", 1)

        assert len(chunks) > 0
        assert all("text" in chunk for chunk in chunks)
        assert all("metadata" in chunk for chunk in chunks)

    def test_chunk_text_metadata(self):
        """Test chunk metadata is correct."""
        from ingest import chunk_text

        text = "Paragraph one.\n\nParagraph two."
        chunks = chunk_text(text, "source.pdf", 5)

        assert chunks[0]["metadata"]["source"] == "source.pdf"
        assert chunks[0]["metadata"]["page"] == 5
        assert "chunk_index" in chunks[0]["metadata"]

    def test_chunk_text_empty(self):
        """Test chunking empty text."""
        from ingest import chunk_text

        chunks = chunk_text("", "test.pdf", 1)

        assert chunks == []

    def test_chunk_text_respects_max_tokens(self):
        """Test chunks don't exceed max tokens."""
        from ingest import chunk_text, estimate_tokens

        # Create long text
        long_text = "\n\n".join(["This is a paragraph with some words."] * 50)
        chunks = chunk_text(long_text, "test.pdf", 1, max_tokens=50)

        for chunk in chunks:
            tokens = estimate_tokens(chunk["text"])
            # Allow some tolerance for overlap
            assert tokens < 100  # max_tokens + buffer for overlap
