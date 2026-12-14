from uuid import uuid4

from app.ingestion.loader import load_document
from app.ingestion.chunker import chunk_documents
from app.ingestion.embeddings import document_embeddings
from app.retrieval.vector import add_chunk
from app.retrieval.bm25 import BM25Retriever

# In-memory BM25 index shared by imports within this Python process.
bm25_retriever = BM25Retriever()

def index_document(file_path: str):
    documents = load_document(file_path)
    chunks = chunk_documents(documents)

    if not chunks:
        return 0

    texts = [chunk.page_content for chunk in chunks]
    vectors = document_embeddings.embed_documents(texts)

    if len(vectors) != len(chunks):
        raise ValueError("Number of embeddings does not match number of chunks")

    bm25_documents = []

    for chunk, vector in zip(chunks, vectors):
        chunk_id = str(uuid4())
        metadata = chunk.metadata.copy()

        add_chunk(
            chunk_id=chunk_id,
            vector=vector,
            text=chunk.page_content,
            metadata=metadata,
        )

        bm25_documents.append({
            "id": chunk_id,
            "text": chunk.page_content,
            "metadata": metadata,
        })

    bm25_retriever.add_documents(bm25_documents)
    return len(chunks)
