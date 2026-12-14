from pathlib import Path
from uuid import uuid4

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
)

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

def load_document(file_path: str):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")

    document_id = str(uuid4())

    if extension == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
    elif extension == ".pdf":
        loader = PyPDFLoader(str(path))
    else:
        loader = Docx2txtLoader(str(path))

    documents = loader.load()

    for document in documents:
        document.metadata["document_id"] = document_id
        document.metadata["source"] = path.name

    return documents
