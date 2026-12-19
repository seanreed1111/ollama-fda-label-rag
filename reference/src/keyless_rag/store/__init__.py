"""The VectorStore Protocol and its adapters."""

from keyless_rag.store.base import Hit, LabelRecord, StoredChunk, VectorStore
from keyless_rag.store.memory import MemoryStore

__all__ = ["Hit", "LabelRecord", "MemoryStore", "StoredChunk", "VectorStore"]
