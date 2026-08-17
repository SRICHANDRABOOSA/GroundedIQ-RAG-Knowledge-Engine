from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    embedding_model: str = "nomic-embed-text"
    generation_model: str = "qwen2.5:7b"
    llm_api_key: str = "ollama"

    chunk_size: int = 800
    chunk_overlap: int = 120
    dense_weight: float = 0.6
    sparse_weight: float = 0.4
    top_k: int = 8
    rerank_top_k: int = 4

    vector_backend: str = "sqlite"
    sqlite_path: Path = Path("data/rag.db")
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    docs_dir: Path = Path("docs")

    host: str = "0.0.0.0"
    port: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
