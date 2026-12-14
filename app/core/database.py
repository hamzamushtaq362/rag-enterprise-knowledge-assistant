from qdrant_client import QdrantClient

# Learning-stage in-memory database. Data is lost when the process exits.
qdrant_client = QdrantClient(":memory:")
COLLECTION_NAME = "knowledge_base"
