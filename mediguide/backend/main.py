"""
FastAPI backend for MediGuide.
Provides REST endpoints for querying and health checks.
"""

import json
from typing import List, Dict, Any
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import API_HOST, API_PORT
from retriever import retrieve, get_document_count, RetrievalResult
from llm import generate_stream, format_sources


app = FastAPI(
    title="MediGuide",
    description="RAG-powered medical document Q&A system",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    """Request model for /ask endpoint."""
    question: str


class AskResponse(BaseModel):
    """Response model for /ask endpoint."""
    answer: str
    sources: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    """Response model for /health endpoint."""
    status: str
    documents_indexed: int


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    Returns system status and document count.
    """
    try:
        doc_count = get_document_count()
        return HealthResponse(
            status="healthy",
            documents_indexed=doc_count
        )
    except Exception as e:
        return HealthResponse(
            status=f"error: {str(e)}",
            documents_indexed=0
        )


@app.post("/ask")
async def ask(request: AskRequest):
    """
    Ask a question and get a streaming response.
    
    Returns SSE stream with:
    - Token events for streaming
    - Sources event at the end
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    result: RetrievalResult = retrieve(request.question)
    
    if result.low_confidence:
        async def low_confidence_stream():
            yield f"data: {json.dumps({'type': 'answer', 'content': 'I couldn\\'t find reliable information in the loaded documents. Please consult a medical professional.'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        
        return StreamingResponse(
            low_confidence_stream(),
            media_type="text/event-stream"
        )
    
    sources = format_sources(result.chunks)
    
    async def response_stream():
        yield f"data: {json.dumps({'type': 'sources', 'content': sources})}\n\n"
        
        async for token in generate_stream(request.question, result.chunks):
            yield f"data: {json.dumps({'type': 'answer', 'content': token})}\n\n"
        
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
    
    return StreamingResponse(
        response_stream(),
        media_type="text/event-stream"
    )


@app.post("/ask/complete", response_model=AskResponse)
async def ask_complete(request: AskRequest):
    """
    Ask a question and get a complete response (non-streaming).
    
    Useful for testing or when streaming is not needed.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    result: RetrievalResult = retrieve(request.question)
    
    if result.low_confidence:
        return AskResponse(
            answer="I couldn't find reliable information in the loaded documents. Please consult a medical professional.",
            sources=[]
        )
    
    from llm import generate
    answer = await generate(request.question, result.chunks)
    sources = format_sources(result.chunks)
    
    return AskResponse(answer=answer, sources=sources)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)