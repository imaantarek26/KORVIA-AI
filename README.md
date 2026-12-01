# KORVIA AI: Organizational Knowledge System

*One Organization. One Intelligence.*

[![CI](https://github.com/imaantarek26/KORVIA-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/imaantarek26/KORVIA-AI/actions/workflows/ci.yml)

## Screenshots

| Dashboard | Chat with cited answer |
|---|---|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Chat](docs/screenshots/chat.png) |
| **Knowledge Hub** | **AI Agents** |
| ![Knowledge Hub](docs/screenshots/knowledge-hub.png) | ![AI Agents](docs/screenshots/agents.png) |

An agent-style RAG application. Staff ask questions in plain English and get
cited, checked answers from company documents, limited to what their role may read.
It uses a local model (Ollama), so documents stay on your machine.

## Architecture
```mermaid
flowchart LR
  U[Upload PDF/DOCX/TXT/MD] --> C[Chunk by heading/page] --> D[(SQLite)]
  Q[Question] --> R[Route] --> W[Rewrite follow-up] --> A[Role and version filter]
  D --> A --> H[Hybrid retrieval<br/>BM25 + embeddings, RRF] -. optional .-> G[Model grades passages]
  G --> N[Generate cited answer] --> V{Verify citations and numbers}
  V -- pass --> O[Answer, sources, checklist]
  V -- fail twice --> P[Quote source] --> O
  O --> T[(Traces and feedback)] --> M[Monitoring and knowledge gaps]
```

## Run on Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe seed.py      # first time only: ERASES the database
.\.venv\Scripts\python.exe run.py       # open http://127.0.0.1:5000
```
On Mac/Linux use `.venv/bin/python` instead.

| Login | Password | Can do |
|---|---|---|
| employee | employee123 | Ask, browse permitted documents, give feedback |
| hr | hr123 | Also upload documents |
| admin | admin123 | Also knowledge gaps and monitoring |

## Turn on the AI models
Install [Ollama](https://ollama.com), then:
```powershell
ollama pull nomic-embed-text   # semantic search
ollama pull llama3.2           # answers and follow-up rewriting
```
| Running | What you get |
|---|---|
| Nothing | Keyword search, quoted passages |
| Embedding model | Also semantic search |
| Chat model | Also written, checked answers |

Model grading of passages is off by default, because small models can reject
correct passages. Turn it on with `ORGLLM_GRADE=1` and compare using `evaluate.py --full`.

Unavailable models are retried after 20 seconds.

## Evaluate
```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --calibrate   # pick a similarity threshold
.\.venv\Scripts\python.exe evaluate.py --full        # whole workflow with the model
```
Calibrate before relying on semantic search, then set the threshold:
`$env:ORGLLM_MIN_SIMILARITY="0.6"` (the default; use your best value). Choose on one set of
questions and report results on different ones.

## API
```powershell
$env:ORGLLM_API_KEYS = "replace-with-a-long-random-key:employee"
.\.venv\Scripts\python.exe run.py
# second window
Invoke-RestMethod http://127.0.0.1:5000/api/ask -Method Post -ContentType application/json `
  -Headers @{Authorization="Bearer replace-with-a-long-random-key"} `
  -Body '{"question":"How do I apply for leave?"}'
```
Keys need at least 16 characters. Each key has one role. `GET /health` reports status.

## Docker and CI
With Docker Desktop and Ollama running on your computer:
```bash
docker compose up --build -d
```
Open http://127.0.0.1:8000. The container has its own demo database.

To run Ollama inside Docker instead (PowerShell):
```powershell
$env:OLLAMA_URL = "http://ollama:11434"
docker compose --profile bundled up --build -d
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull llama3.2
```
`.github/workflows/ci.yml` runs the tests, the offline quality gate, a Docker
build and a container health check on each push.

## Check your own files
```powershell
.\.venv\Scripts\python.exe check_files.py "C:\path\policy.pdf" "C:\path\sop.docx"
```
It previews the extracted passages without saving anything.

## Code map
| File | Purpose |
|---|---|
| `orgllm/agent.py` | Workflow, grounding check, procedure checklist |
| `orgllm/retrieval.py` | Keyword and hybrid search |
| `orgllm/vectors.py` | Embedding cache |
| `orgllm/llm.py` | Ollama client |
| `orgllm/db.py` | Storage, versions, access filter |
| `orgllm/ingest.py` | File reading and chunking |
| `orgllm/app.py` | Web app, API, feedback, monitoring |
| `orgllm/dashboard.py` | Home page figures |

## Known limits
- The grounding check confirms citations exist and numbers appear in the cited
  text. It cannot prove that every statement is correct.
- The evaluation sets are too small to claim general accuracy.
- If a written answer fails the checks twice, the best passage is quoted, even
  when it does not answer the question.
- Search runs in Python over every permitted chunk: suitable for hundreds of
  chunks, not millions. Use pgvector or Qdrant to scale.
- Scanned PDFs need OCR.
- Not production ready: demo passwords, no user management, HTTPS or document
  deletion. The login limit resets on restart. Admins can see logged questions.

## Roadmap
Conflict detection, cross-encoder re-ranking, department permissions, user
management, OCR, Urdu and Roman Urdu support.
