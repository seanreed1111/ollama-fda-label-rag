"""The only code that knows which VectorStore adapters exist."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from keyless_rag.settings import Settings
from keyless_rag.store import MemoryStore, VectorStore


@asynccontextmanager
async def open_store(settings: Settings) -> AsyncGenerator[VectorStore]:
    match settings.vector_store:
        case "memory":
            yield MemoryStore()
        case "pgvector":
            from keyless_rag.store.pgvector import PgvectorStore

            store = await PgvectorStore.open(
                settings.database_url, dimensions=settings.embed_dimensions
            )
            try:
                yield store
            finally:
                await store.close()
