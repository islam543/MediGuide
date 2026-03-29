# MediGuide

RAG-powered medical document Q&A system.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Frontend (index.html)                            │
│              Chat UI with streaming response display                 │
│              EventSource API for SSE stream                          │
└─────────────────────────────────┬───────────────────────────────────┘
                                  │ SSE / HTTP
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     Backend (FastAPI:8000)                          │
│                                                                      │
│   POST /ask ──────▶ retriever.retrieve() ──▶ llm.generate_stream()   │
│        │                    │                          │             │
│        │                    ▼                          ▼             │
│        │              ChromaDB                   Ollama API         │
│        │           (Vector Store)            (POST /api/generate)   │
│        │                                         │                  │
│        ▼                                          ▼                  │
│   StreamingResponse ──────────────────────── SSE Stream             │
│                                                                      │
│   GET /health ─────▶ { status, doc_count }                          │
│                                                                      │
│   config.py ◀─────── All constants centralized                      │
└─────────────────────────────────────────────────────────────────────┘
                                  ▲
                                  │
              ┌───────────────────┴───────────────────┐
              │                                       │
    ┌─────────┴─────────┐                 ┌──────────┴──────────┐
    │ ingest.py         │                 │ docs/*.pdf          │
    │ - PDF parsing      │                 │ (User's medical     │
    │ - Chunking         │────────────────▶  documents)          │
    │ - Embedding        │                 └─────────────────────┘
    │ - ChromaDB ingest  │
    └───────────────────┘
```

## Setup

### 1. Install Ollama and Download Model

```bash
# Download and install Ollama from: https://ollama.ai

# Pull the glm-5 model
ollama pull glm-5

# Verify Ollama is running
ollama list
```

### 2. Install Python Dependencies

```bash
cd mediguide
pip install -r requirements.txt
```

### 3. Add Your Documents

Place your PDF medical documents in the `docs/` folder:

```bash
cp /path/to/your/medical/documents/*.pdf mediguide/docs/
```

### 4. Ingest Documents into ChromaDB

```bash
cd mediguide
python -m backend.ingest
# Or specify a custom folder:
python -m backend.ingest --folder /path/to/pdfs
```

### 5. Run the Server

```bash
cd mediguide
python -m backend.main
```

The server will start at `http://localhost:8000`.

### 6. Open the Frontend

Open `mediguide/frontend/index.html` in your browser, or serve it:

```bash
cd mediguide/frontend
python -m http.server 3000
# Then open http://localhost:3000
```

## API Endpoints

### POST /ask

Submit a question and receive a streaming SSE response.

```json
// Request
{
  "question": "What are the side effects of aspirin?"
}

// Response (SSE Stream)
data: {"type": "sources", "content": [...]}
data: {"type": "answer", "content": "Based on..."}
data: {"type": "answer", "content": " the documents..."}
data: {"type": "done"}
```

### POST /ask/complete

Submit a question and receive a complete response (non-streaming).

```json
// Request
{
  "question": "What are the side effects of aspirin?"
}

// Response
{
  "answer": "Based on the provided documents...",
  "sources": [
    {
      "source": "medication_guide.pdf",
      "page": 5,
      "score": 0.85,
      "text": "Common side effects include..."
    }
  ]
}
```

### GET /health

Check system status and document count.

```json
{
  "status": "healthy",
  "documents_indexed": 150
}
```

## Configuration

All configuration is in `backend/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `CHROMA_PATH` | `./chroma_db` | ChromaDB persistence location |
| `DOCS_PATH` | `./docs` | Default PDF folder for ingestion |
| `EMBED_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `LLM_MODEL` | `glm-5` | Ollama model name |
| `LLM_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `TOP_K` | `5` | Number of chunks to retrieve |
| `SIMILARITY_THRESHOLD` | `0.35` | Minimum similarity for confidence |
| `MAX_CHUNK_TOKENS` | `400` | Maximum tokens per chunk |
| `OVERLAP_CHARS` | `200` | Character overlap between chunks |
| `API_PORT` | `8000` | FastAPI server port |

## Known Limitations

### RAG Failure Modes

1. **Context Limitations**
   - Only answers based on ingested documents
   - Cannot answer questions outside the provided knowledge base
   - May miss information if chunking splits relevant passages

2. **Retrieval Challenges**
   - Semantic similarity may not capture all relevant passages
   - Low similarity scores trigger fallback responses
   - Multi-hop reasoning questions may not be fully answered

3. **Chunking Artifacts**
   - Information split across pages may lose context
   - Tables and figures in PDFs may not be parsed correctly
   - Overlapping chunks may cause redundant information

4. **Model Limitations**
   - LLM may hallucinate if context is ambiguous
   - System prompt constrains but doesn't eliminate errors
   - Medical accuracy depends on source document quality

5. **Performance**
   - First query is slower (model loading)
   - Large document collections require more memory
   - Concurrent requests may slow responses

### Best Practices

- Keep PDFs well-formatted with clear section headers
- Use smaller focused documents rather than large consolidated files
- Verify important information with original sources
- Consider consulting medical professionals for critical decisions

## Development

### Running Tests

```bash
pytest tests/
```

### Project Structure

```
mediguide/
├── backend/
│   ├── __init__.py
│   ├── config.py      # Centralized configuration
│   ├── ingest.py      # PDF ingestion pipeline
│   ├── retriever.py   # Vector search module
│   ├── llm.py         # Ollama integration
│   └── main.py        # FastAPI application
├── frontend/
│   └── index.html     # Chat UI
├── docs/              # PDF documents (empty)
├── chroma_db/         # ChromaDB storage (created after ingestion)
├── requirements.txt
└── README.md
```

## License

MIT License