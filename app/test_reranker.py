from app.retrieval.reranker import CrossEncoderReranker

def main():
    documents = [
        {
            "id": "1",
            "text": "Employees receive 20 annual leave days.",
            "metadata": {"source": "company-policy.txt"},
        },
        {
            "id": "2",
            "text": "The office kitchen closes at 5 PM.",
            "metadata": {"source": "office-guide.txt"},
        },
        {
            "id": "3",
            "text": "Leave requests should be submitted three working days in advance.",
            "metadata": {"source": "company-policy.txt"},
        },
    ]

    reranker = CrossEncoderReranker()
    results = reranker.rerank(
        query="How many annual leave days are employees entitled to?",
        documents=documents,
        limit=3,
    )

    for result in results:
        print(result["rerank_score"], result["text"])

if __name__ == "__main__":
    main()
