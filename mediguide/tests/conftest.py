"""
Pytest configuration and fixtures for MediGuide tests.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add backend to path for imports
backend_path = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_path))


@pytest.fixture
def mock_chroma_collection():
    """Mock ChromaDB collection for testing."""
    collection = MagicMock()
    collection.count.return_value = 100
    collection.query.return_value = {
        "documents": [["Sample medical text about symptoms."]],
        "metadatas": [[{"source": "test.pdf", "page": 1, "chunk_index": 0}]],
        "distances": [[0.2]],
    }
    return collection


@pytest.fixture
def mock_embed_model():
    """Mock SentenceTransformer model for testing."""
    model = MagicMock()
    model.encode.return_value = [[0.1] * 384]  # Mock embedding
    return model


@pytest.fixture
def sample_chunks():
    """Sample context chunks for testing."""
    return [
        {
            "text": "Aspirin is commonly used for pain relief and reducing inflammation.",
            "metadata": {"source": "medication_guide.pdf", "page": 5, "chunk_index": 0},
            "score": 0.85,
        },
        {
            "text": "Common side effects include stomach irritation and increased bleeding risk.",
            "metadata": {"source": "medication_guide.pdf", "page": 6, "chunk_index": 1},
            "score": 0.78,
        },
    ]


@pytest.fixture
def sample_pdf_text():
    """Sample PDF text for testing ingestion."""
    return """
    Medical Guide: Pain Management
    
    Chapter 1: Over-the-Counter Medications
    
    Aspirin (acetylsalicylic acid) is one of the most widely used medications worldwide.
    It belongs to a class of drugs called nonsteroidal anti-inflammatory drugs (NSAIDs).
    
    Indications:
    - Pain relief (analgesic)
    - Fever reduction (antipyretic)
    - Anti-inflammatory effects
    - Cardiovascular protection (low-dose)
    
    Common Side Effects:
    - Stomach irritation and ulcers
    - Increased bleeding risk
    - Allergic reactions in sensitive individuals
    """
