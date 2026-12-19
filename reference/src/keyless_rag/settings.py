"""Every setting the app reads, from environment variables prefixed KEYLESS_RAG_."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KEYLESS_RAG_", extra="ignore")

    # Local-only default; Compose passes the real URL for the db service.
    database_url: str = "postgresql://rag:local-only-FAKEFAKEFAKE@localhost:5432/rag"
