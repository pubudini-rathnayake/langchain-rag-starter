from functools import lru_cache

from app.core.config import settings


@lru_cache(maxsize=1)
def get_embeddings():
    """Create the configured embedding model once per application process."""
    provider = settings.embedding_provider.strip().lower()

    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini."
            )

        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=settings.gemini_api_key,
        )

    if provider in {"local", "sentence-transformers"}:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise ImportError(
                "Local embeddings need optional dependencies. "
                "Install them with: pip install -r requirements-local.txt"
            ) from exc

        return HuggingFaceEmbeddings(
            model_name=settings.local_embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    raise ValueError("EMBEDDING_PROVIDER must be 'gemini' or 'local'.")
