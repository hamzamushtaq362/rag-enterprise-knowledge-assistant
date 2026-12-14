from pathlib import Path

from app.ingestion.embeddings import document_embeddings
from app.ingestion.indexer import index_document, bm25_retriever
from app.retrieval.vector import create_collection
from app.retrieval.hybrid import HybridRetriever

def main():
    sample_file = Path("data/documents/company-policy.txt")

    # Collection dimension is derived from the actual embedding model output.
    sample_vector = document_embeddings.embed_query("dimension check")
    create_collection(vector_size=len(sample_vector), recreate=True)

    chunk_count = index_document(str(sample_file))
    print(f"Indexed {chunk_count} chunks.")

    retriever = HybridRetriever(bm25_retriever=bm25_retriever)
    results = retriever.search(
        "How many annual leave days do employees receive?"
    )

    for item in results:
        print("-" * 80)
        print("Chunk ID:", item["id"])
        print("RRF score:", item.get("rrf_score"))
        print("Rerank score:", item.get("rerank_score"))
        print("Metadata:", item.get("metadata"))
        print(item["text"])

if __name__ == "__main__":
    main()
