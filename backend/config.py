"""Application settings for MediPulse AI."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "MediPulse AI"
    app_version: str = "2.0.0"
    environment: str = "development"

    pinecone_api_key: str = ""
    pinecone_index_name: str = "medical-chatbot"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_threshold: float = 0.25

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"
    ollama_timeout_seconds: float = 60.0

    fda_api_key: str = ""
    ncbi_api_key: str = ""

    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600
    session_max_turns: int = 4

    bm25_corpus_path: Path = Path("data/bm25_corpus.jsonl")
    data_dir: Path = Path("data")
    runtime_db_path: Path = Path(".runtime/medipulse.db")

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )

    skip_model_load: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
