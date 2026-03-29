"""
LLM generation module for MediGuide.
Streams responses from Ollama API with retrieved context.
"""

import json
from typing import AsyncGenerator, List, Dict, Any

import httpx

from config import LLM_MODEL, LLM_BASE_URL


SYSTEM_PROMPT = """You are MediGuide, a medical document assistant. You answer questions based ONLY on the provided context from medical documents.

Important guidelines:
1. Answer questions using ONLY the information in the numbered context below
2. If the context doesn't contain relevant information, say so clearly
3. Always cite the source (e.g., "According to Document Name, page X...")
4. Never make up medical information not in the context
5. Be precise and helpful while staying within the scope of provided documents

Remember: This is for informational purposes only and does not replace professional medical advice."""


def build_prompt(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    """
    Build the prompt with context chunks.

    Args:
        query: User question
        context_chunks: Retrieved context chunks with metadata

    Returns:
        Formatted prompt string
    """
    context_text = ""
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk["metadata"].get("source", "Unknown")
        page = chunk["metadata"].get("page", "?")
        text = chunk["text"]
        context_text += f"[Context {i}] Source: {source}, Page {page}\n{text}\n\n"

    prompt = f"""Context from medical documents:

{context_text}

---

User Question: {query}

Please answer the question based ONLY on the context provided above. Include relevant source citations."""

    return prompt


async def generate_stream(
    query: str, context_chunks: List[Dict[str, Any]]
) -> AsyncGenerator[str, None]:
    """
    Generate streaming response from Ollama.

    Args:
        query: User question
        context_chunks: Retrieved context chunks

    Yields:
        Tokens from the LLM response
    """
    prompt = build_prompt(query, context_chunks)

    url = f"{LLM_BASE_URL}/api/generate"

    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": True,
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()

            async for line in response.aiter_lines():
                if line.strip():
                    try:
                        data = json.loads(line)
                        if "response" in data:
                            yield data["response"]
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue


async def generate(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    """
    Generate non-streaming response from Ollama.

    Args:
        query: User question
        context_chunks: Retrieved context chunks

    Returns:
        Complete LLM response
    """
    prompt = build_prompt(query, context_chunks)

    url = f"{LLM_BASE_URL}/api/generate"

    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "")


def format_sources(context_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Format sources for frontend display.

    Args:
        context_chunks: Retrieved context chunks

    Returns:
        List of source dicts with filename, page, score
    """
    sources = []
    for chunk in context_chunks:
        sources.append(
            {
                "source": chunk["metadata"].get("source", "Unknown"),
                "page": chunk["metadata"].get("page", "?"),
                "score": round(chunk.get("score", 0), 3),
                "text": chunk["text"][:200] + "..."
                if len(chunk["text"]) > 200
                else chunk["text"],
            }
        )
    return sources
