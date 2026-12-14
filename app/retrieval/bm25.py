from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self):
        self.documents = []
        self.bm25 = None

    def build_index(self):
        if not self.documents:
            self.bm25 = None
            return

        tokenized_documents = [
            document["text"].lower().split()
            for document in self.documents
        ]
        self.bm25 = BM25Okapi(tokenized_documents)

    def add_documents(self, documents):
        self.documents.extend(documents)
        self.build_index()

    def search(self, query: str, limit: int = 5):
        if self.bm25 is None:
            raise ValueError("BM25 index has not been built")

        query_tokens = query.lower().split()
        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )[:limit]

        return [
            {
                **self.documents[index],
                "score": float(scores[index]),
                "rank": rank + 1,
            }
            for rank, index in enumerate(ranked_indices)
        ]
