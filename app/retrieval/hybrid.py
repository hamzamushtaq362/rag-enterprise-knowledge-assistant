from app.ingestion.embeddings import query_embeddings
from app.retrieval.vector import search_vectors
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker

class HybridRetriever:
    def __init__(self, bm25_retriever, reranker=None):
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker or CrossEncoderReranker()

    def search(
        self,
        query: str,
        bm25_limit: int = 20,
        vector_limit: int = 20,
        fusion_limit: int = 20,
        final_limit: int = 5,
    ):
        bm25_results = self.bm25_retriever.search(
            query=query,
            limit=bm25_limit,
        )

        query_vector = query_embeddings.embed_query(query)
        vector_results = search_vectors(
            query_vector=query_vector,
            limit=vector_limit,
        )

        fused_results = reciprocal_rank_fusion(
            bm25_results=bm25_results,
            vector_results=vector_results,
            k=60,
            limit=fusion_limit,
        )

        return self.reranker.rerank(
            query=query,
            documents=fused_results,
            limit=final_limit,
        )
