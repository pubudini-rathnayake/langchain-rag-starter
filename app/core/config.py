from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    embedding_provider: str = "gemini"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_db_path: str = "./chroma_db"
    collection_name: str = "rag_collection"
    chunk_size: int = 700
    chunk_overlap: int = 100
    retrieval_k: int = 4
    max_upload_size_mb: int = 20
    upload_dir: str = "./data/uploads"


settings = Settings()
