"""
PDF ingestion pipeline for MediGuide.
Parses PDFs, chunks text, embeds with sentence-transformers, and stores in ChromaDB.
"""

import sys
from pathlib import Path
from typing import List, Dict, Any

import pdfplumber
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

from config import (
    CHROMA_PATH,
    DOCS_PATH,
    EMBED_MODEL_NAME,
    CHROMA_COLLECTION_NAME,
    MAX_CHUNK_TOKENS,
    OVERLAP_CHARS,
)


def estimate_tokens(text: str) -> int:
    """
    Estimate token count using whitespace split with multiplier.
    Approximation: tokens ≈ words * 1.3
    """
    word_count = len(text.split())
    return int(word_count * 1.3)


def chunk_text(
    text: str,
    source: str,
    page_num: int,
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_chars: int = OVERLAP_CHARS,
) -> List[Dict[str, Any]]:
    """
    Chunk text by paragraphs with overlap.

    Args:
        text: Full page text to chunk
        source: Source filename
        page_num: Page number in the PDF
        max_tokens: Maximum tokens per chunk
        overlap_chars: Characters to overlap from previous chunk

    Returns:
        List of chunk dicts with text, metadata
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    if not paragraphs:
        return []

    chunks = []
    current_chunk = ""
    current_tokens = 0
    chunk_index = 0
    overlap_buffer = ""

    for para in paragraphs:
        para_tokens = estimate_tokens(para)

        if current_tokens + para_tokens <= max_tokens:
            current_chunk += para + "\n\n"
            current_tokens += para_tokens
        else:
            if current_chunk.strip():
                chunks.append(
                    {
                        "text": current_chunk.strip(),
                        "metadata": {
                            "source": source,
                            "page": page_num,
                            "chunk_index": chunk_index,
                        },
                    }
                )
                chunk_index += 1

            overlap_buffer = (
                current_chunk[-overlap_chars:]
                if len(current_chunk) > overlap_chars
                else current_chunk
            )
            current_chunk = overlap_buffer + para + "\n\n"
            current_tokens = estimate_tokens(current_chunk)

    if current_chunk.strip():
        chunks.append(
            {
                "text": current_chunk.strip(),
                "metadata": {
                    "source": source,
                    "page": page_num,
                    "chunk_index": chunk_index,
                },
            }
        )

    return chunks


def process_pdfs(folder_path: Path) -> None:
    """
    Process all PDFs in a folder and ingest into ChromaDB.

    Args:
        folder_path: Path to folder containing PDF files
    """
    if not folder_path.exists():
        print(f"Error: Folder {folder_path} does not exist")
        sys.exit(1)

    pdf_files = list(folder_path.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {folder_path}")
        return

    print(f"Found {len(pdf_files)} PDF file(s)")
    print("Loading embedding model...")

    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    print("Initializing ChromaDB...")
    chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_PATH), settings=Settings(anonymized_telemetry=False)
    )

    collection = chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    total_chunks = 0

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        all_chunks = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text()

                    if text:
                        page_chunks = chunk_text(
                            text, source=pdf_path.name, page_num=page_num
                        )
                        all_chunks.extend(page_chunks)

                print(f"  - Pages: {len(pdf.pages)}, Chunks: {len(all_chunks)}")
        except Exception as e:
            print(f"  - Error processing {pdf_path.name}: {e}")
            continue

        if all_chunks:
            texts = [c["text"] for c in all_chunks]
            metadatas = [c["metadata"] for c in all_chunks]
            ids = [f"{pdf_path.stem}_{i}" for i in range(len(all_chunks))]

            embeddings = embed_model.encode(texts, show_progress_bar=False)

            collection.add(
                documents=texts,
                embeddings=embeddings.tolist(),
                metadatas=metadatas,
                ids=ids,
            )

            total_chunks += len(all_chunks)
            print(f"  - Ingested {len(all_chunks)} chunks")

    print(f"\n{'=' * 50}")
    print(f"Ingestion complete!")
    print(f"Total chunks stored: {total_chunks}")
    print(f"ChromaDB location: {CHROMA_PATH}")


def main():
    """Main entry point for ingestion."""
    import argparse

    parser = argparse.ArgumentParser(description="Ingest PDFs into MediGuide")
    parser.add_argument(
        "--folder",
        type=Path,
        default=DOCS_PATH,
        help=f"Folder containing PDFs (default: {DOCS_PATH})",
    )

    args = parser.parse_args()
    process_pdfs(args.folder)


if __name__ == "__main__":
    main()
