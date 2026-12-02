from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import Chroma

from app.core.config import settings
from app.services.embedder import get_embeddings


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Return the persistent Chroma collection for this process."""
    Path(settings.chroma_db_path).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_db_path,
    )
