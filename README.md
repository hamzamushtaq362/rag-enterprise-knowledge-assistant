# Enterprise Knowledge Assistant — current progress

This archive contains the code implemented so far in the Advanced RAG mini-project.

## Implemented
- PDF, TXT, and DOCX document loading
- Recursive text chunking
- Google Gemini document/query embeddings (`langchain-google-genai`)
- Qdrant vector storage and similarity search
- BM25 keyword retrieval
- Reciprocal Rank Fusion (RRF)
- Hybrid retrieval (BM25 + vector + RRF)
- Cross-encoder reranking

## Not implemented yet
The following items were still pending when this archive was assembled:
- Context builder
- Gemini answer generation / grounded prompt
- Source citation formatting in generated answers
- FastAPI document upload and chat endpoints
- Full end-to-end tests and RAG evaluation
- Persistent BM25 storage and production-grade Qdrant persistence
- Document update/deletion and robust error handling

This is a snapshot of the work completed so far, not a finished production application.

## Requirements
Recommended: Python 3.12 in a virtual environment. Sentence Transformers / PyTorch compatibility can lag on newer Python versions.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your Google API key:
```env
GOOGLE_API_KEY=your_google_api_key
```

## Run the API
```bash
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000/` for the basic health response and `/docs` for FastAPI docs.

## Run the retrieval demo
From the project root:
```bash
python -m app.test_indexer
```
The demo creates an in-memory Qdrant collection, indexes `data/documents/company-policy.txt`, and runs hybrid retrieval with reranking.

The Qdrant client is intentionally configured in memory for this learning stage. Its data disappears when the Python process exits. The BM25 index is also in memory. The demo should therefore be run as a single process from a fresh start.

## Project layout
```text
app/
  core/          settings and Qdrant client
  ingestion/     loading, chunking, embeddings, indexing
  retrieval/     vector, BM25, fusion, reranking, hybrid search
  api/routes/    reserved for upcoming API routes
  services/      reserved for upcoming application services
  models/        reserved for upcoming data models
  main.py
data/documents/
tests/
```

## Important notes
- Set the Qdrant collection vector size from the actual embedding output; do not hardcode it.
- `gemini-embedding-2-preview` is the embedding model configured in this snapshot. If Google changes availability or your account cannot access it, replace it with a currently supported embedding model and keep the collection dimensions consistent.
- The cross-encoder downloads its model on first use and runs locally.
- BM25 currently uses simple whitespace tokenization; improve tokenization and persistence during hardening.
