"""Every setting the app reads, from environment variables prefixed KEYLESS_RAG_.

A setting with exactly two choices is a boolean whose name reads true when the flag is
true, with false as the safe default (KEYLESS_RAG_REBUILDS_INDEX).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KEYLESS_RAG_", extra="ignore")

    # Local-only default; Compose passes the real URL for the db service.
    database_url: str = "postgresql://rag:local-only-FAKEFAKEFAKE@localhost:5432/rag"
    ollama_url: str = "http://localhost:11434"
    dailymed_url: str = "https://dailymed.nlm.nih.gov/dailymed/"
    labels_file: Path = PACKAGE_DIR / "labels.toml"

    embed_model: str = "qwen3-embedding:0.6b"
    embed_dimensions: int = 1024
    embed_batch_size: int = 16
    max_chunk_tokens: int = 800

    # Which VectorStore adapter to use. "memory" keeps everything in this process and
    # is for tests; the API and the indexer share an index only through pgvector.
    vector_store: Literal["pgvector", "memory"] = "pgvector"

    # true: re-download and re-embed every label even when the index is current.
    rebuilds_index: bool = False

    http_timeout_seconds: float = 120.0
