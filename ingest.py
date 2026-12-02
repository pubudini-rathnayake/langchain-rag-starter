"""Document loading, chunking, and indexing helpers.

Run python ingest.py to index PDF and TXT files under data/sample_docs/.
Files uploaded through the API use this same ingestion pipeline.
"""

import hashlib
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.services.vectorstore import get_vectorstore


DOCS_PATH = Path("data/sample_docs")
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def discover_files(source_path: str | Path) -> list[Path]:
    """Return supported files at a path, recursively for directories."""
    path = Path(source_path)
    if not path.exists():
        return []
    candidates = [path] if path.is_file() else sorted(
        item for item in path.rglob("*") if item.is_file()
    )
    return [
        item for item in candidates
        if item.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def load_documents(source_path: str | Path = DOCS_PATH) -> list[Document]:
    """Load PDF and TXT files while preserving source and page metadata."""
    documents: list[Document] = []
    for file_path in discover_files(source_path):
        loader = (
            PyMuPDFLoader(str(file_path))
            if file_path.suffix.lower() == ".pdf"
            else TextLoader(str(file_path), encoding="utf-8")
        )
        for document in loader.load():
            document.metadata["source"] = str(file_path)
            document.metadata["file_name"] = file_path.name
            document.metadata["file_type"] = file_path.suffix.lower().lstrip(".")
            documents.append(document)
    return documents


def split_documents(
    documents: Iterable[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split documents into overlapping chunks without losing metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=(
            settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        ),
        add_start_index=True,
    )
    return splitter.split_documents(list(documents))


def create_document_ids(chunks: Iterable[Document]) -> list[str]:
    """Create stable IDs so re-ingesting identical chunks updates existing IDs."""
    ids: list[str] = []
    for chunk in chunks:
        payload = (
            f"{chunk.metadata.get('source', '')}|"
            f"{chunk.metadata.get('page', '')}|"
            f"{chunk.metadata.get('start_index', '')}|"
            f"{chunk.page_content}"
        ).encode("utf-8")
        ids.append(hashlib.sha256(payload).hexdigest())
    return ids


def ingest_documents(documents: list[Document]) -> dict[str, int]:
    chunks = split_documents(documents)
    if chunks:
        get_vectorstore().add_documents(
            documents=chunks,
            ids=create_document_ids(chunks),
        )
    return {"document_count": len(documents), "chunk_count": len(chunks)}


def ingest_path(source_path: str | Path) -> dict[str, int]:
    return ingest_documents(load_documents(source_path))


def ingest() -> None:
    DOCS_PATH.mkdir(parents=True, exist_ok=True)
    print(f"Loading PDF and TXT files from {DOCS_PATH}...")
    result = ingest_path(DOCS_PATH)
    print(f"Loaded {result['document_count']} document page(s).")
    print(f"Indexed {result['chunk_count']} chunk(s).")
    if result["chunk_count"] == 0:
        print("No supported documents found. Add PDF or TXT files and retry.")
    else:
        print("Indexing completed successfully.")


if __name__ == "__main__":
    ingest()
