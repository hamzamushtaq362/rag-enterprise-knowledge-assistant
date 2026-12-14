from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.core.config import settings

if not settings.GOOGLE_API_KEY:
    raise RuntimeError(
        "Set GOOGLE_API_KEY (or GEMINI_API_KEY) in your .env file."
    )

document_embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    task_type="RETRIEVAL_DOCUMENT",
    google_api_key=settings.GOOGLE_API_KEY,
)

query_embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    task_type="RETRIEVAL_QUERY",
    google_api_key=settings.GOOGLE_API_KEY,
)
