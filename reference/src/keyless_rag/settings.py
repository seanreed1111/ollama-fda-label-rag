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
    # Chunks per embedding request. CPU embedding runs about 1 to 5 seconds a chunk, so
    # small batches keep each request well inside embed_timeout_seconds.
    embed_batch_size: int = 8
    embed_timeout_seconds: float = 600.0
    embed_retries: int = 3
    max_chunk_tokens: int = 800

    # Which VectorStore adapter to use. "memory" keeps everything in this process and
    # is for tests; the API and the indexer share an index only through pgvector.
    vector_store: Literal["pgvector", "memory"] = "pgvector"

    # true: re-download and re-embed every label even when the index is current.
    rebuilds_index: bool = False

    http_timeout_seconds: float = 120.0

    answer_model: str = "qwen3.5:4b"
    # The whole /ask request, retries included. CPU answers take 30 to 120 seconds.
    request_deadline_seconds: float = 180.0
    passages: int = 4  # label passages the answer model reads per question
    # Cosine similarity below which a passage doesn't count as an answer. If no passage
    # clears it, the API refuses instead of asking the model.
    similarity_floor: float = 0.3
    num_ctx: int = 8192  # Ollama context window per request; too small cuts passages

    # true: log question text and prompts. Off by default, since questions can hold
    # health details.
    logs_prompts: bool = False
