"""
Centralized configuration for MediGuide application.
All paths, model names, and thresholds are defined here.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "chroma_db"
DOCS_PATH = BASE_DIR / "docs"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "glm-5"
LLM_BASE_URL = "http://localhost:11434"

CHROMA_COLLECTION_NAME = "mediguide"

TOP_K = 5
SIMILARITY_THRESHOLD = 0.35

MAX_CHUNK_TOKENS = 400
OVERLAP_CHARS = 200

API_HOST = "0.0.0.0"
API_PORT = 8000
