from app.core.config import settings


def test_embedding_configuration_has_supported_default():
    assert settings.embedding_provider in {"gemini", "local"}


def test_local_embedding_model_is_configured():
    assert settings.local_embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
