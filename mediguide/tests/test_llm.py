"""
Tests for the LLM module.
"""

import sys
from pathlib import Path

import pytest

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


class TestBuildPrompt:
    """Tests for the build_prompt function."""

    def test_build_prompt_basic(self, sample_chunks):
        """Test build_prompt creates a valid prompt string."""
        from llm import build_prompt

        prompt = build_prompt("What are the side effects?", sample_chunks)

        assert "What are the side effects?" in prompt
        assert "medication_guide.pdf" in prompt
        assert "Aspirin" in prompt
        assert "Context 1" in prompt
        assert "Context 2" in prompt

    def test_build_prompt_empty_chunks(self):
        """Test build_prompt handles empty chunks."""
        from llm import build_prompt

        prompt = build_prompt("Test question", [])

        assert "Test question" in prompt
        assert "Context from medical documents" in prompt

    def test_build_prompt_includes_page_numbers(self, sample_chunks):
        """Test build_prompt includes page numbers."""
        from llm import build_prompt

        prompt = build_prompt("Query", sample_chunks)

        assert "Page 5" in prompt
        assert "Page 6" in prompt


class TestFormatSources:
    """Tests for the format_sources function."""

    def test_format_sources_basic(self, sample_chunks):
        """Test format_sources returns formatted source list."""
        from llm import format_sources

        sources = format_sources(sample_chunks)

        assert len(sources) == 2
        assert sources[0]["source"] == "medication_guide.pdf"
        assert sources[0]["page"] == 5
        assert sources[0]["score"] == 0.85

    def test_format_sources_truncates_text(self):
        """Test format_sources truncates long text."""
        from llm import format_sources

        long_text = "A" * 300
        chunks = [
            {
                "text": long_text,
                "metadata": {"source": "test.pdf", "page": 1},
                "score": 0.9,
            }
        ]

        sources = format_sources(chunks)

        assert len(sources[0]["text"]) < len(long_text)
        assert sources[0]["text"].endswith("...")

    def test_format_sources_empty_chunks(self):
        """Test format_sources handles empty chunks."""
        from llm import format_sources

        sources = format_sources([])

        assert sources == []
