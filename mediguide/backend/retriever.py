"""
Retrieval module for MediGuide.
Embeds queries and searches ChromaDB for relevant context chunks.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

from config import (
    CHROMA_PATH,
    EMBED_MODEL_NAME,
    CHROMA_COLLECTION_NAME,
    TOP_K,
    SIMILARITY_THRESHOLD,
)


@dataclass
class RetrievalResult:
    """Container for retrieval results."""

    chunks: List[Dict[str, Any]]
    low_confidence: bool


_embed_model: Optional[SentenceTransformer] = None
_chroma_client: Optional[chromadb.Client] = None
_collection: Optional[chromadb.Collection] = None


def _get_embed_model() -> SentenceTransformer:
    """Lazy-load the embedding model."""
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def _get_collection() -> chromadb.Collection:
    """Lazy-load the ChromaDB collection."""
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_PATH), settings=Settings(anonymized_telemetry=False)
        )
        _collection = _chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
    return _collection


def retrieve(query: str, top_k: int = TOP_K) -> RetrievalResult:
    """
    Retrieve relevant context chunks for a query.

    Args:
        query: User question to search for
        top_k: Number of chunks to retrieve

    Returns:
        RetrievalResult with chunks and low_confidence flag
    """
    embed_model = _get_embed_model()
    collection = _get_collection()

    query_embedding = embed_model.encode([query], show_progress_bar=False)[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"] or not results["documents"][0]:
        return RetrievalResult(chunks=[], low_confidence=True)

    chunks = []
    raw_docs = results["documents"][0]
    raw_metadatas = results["metadatas"][0]
    raw_distances = results["distances"][0]

    for doc, metadata, distance in zip(raw_docs, raw_metadatas, raw_distances):
        similarity = 1 - distance
        chunks.append({"text": doc, "metadata": metadata, "score": similarity})

    best_score = chunks[0]["score"] if chunks else 0
    low_confidence = best_score < SIMILARITY_THRESHOLD

    return RetrievalResult(chunks=chunks, low_confidence=low_confidence)


def get_document_count() -> int:
    """
    Get the total number of documents in the collection.

    Returns:
        Number of chunks stored in ChromaDB
    """
    collection = _get_collection()
    return collection.count()
