def reciprocal_rank_fusion(
    bm25_results: list,
    vector_results: list,
    k: int = 60,
    limit: int = 10,
):
    fused_results = {}

    for rank, result in enumerate(bm25_results, start=1):
        chunk_id = str(result["id"])

        if chunk_id not in fused_results:
            fused_results[chunk_id] = {
                "id": chunk_id,
                "text": result["text"],
                "metadata": result.get("metadata", {}),
                "rrf_score": 0.0,
                "bm25_rank": None,
                "vector_rank": None,
            }

        fused_results[chunk_id]["rrf_score"] += 1 / (k + rank)
        fused_results[chunk_id]["bm25_rank"] = rank

    for rank, result in enumerate(vector_results, start=1):
        chunk_id = str(result.id)

        if chunk_id not in fused_results:
            payload = result.payload or {}
            fused_results[chunk_id] = {
                "id": chunk_id,
                "text": payload.get("text", ""),
                "metadata": {
                    key: value for key, value in payload.items()
                    if key != "text"
                },
                "rrf_score": 0.0,
                "bm25_rank": None,
                "vector_rank": None,
            }

        fused_results[chunk_id]["rrf_score"] += 1 / (k + rank)
        fused_results[chunk_id]["vector_rank"] = rank

    ranked_results = sorted(
        fused_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )
    return ranked_results[:limit]
