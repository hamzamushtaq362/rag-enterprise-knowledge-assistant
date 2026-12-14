from qdrant_client.models import Distance, VectorParams, PointStruct
from app.core.database import qdrant_client, COLLECTION_NAME

def create_collection(vector_size: int, recreate: bool = False):
    if recreate and qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.delete_collection(COLLECTION_NAME)

    if not qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )

def add_chunk(
    chunk_id: str,
    vector: list[float],
    text: str,
    metadata: dict,
):
    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(
                id=chunk_id,
                vector=vector,
                payload={"text": text, **metadata},
            )
        ],
    )

def search_vectors(query_vector: list[float], limit: int = 5):
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit,
    )
    return results.points
