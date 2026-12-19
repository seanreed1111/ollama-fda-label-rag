"""The VectorStore Protocol: the only four things the app asks of an index.

The indexer asks what's already there and replaces one label's chunks; the API searches
one or more drugs' chunks; /ready checks the store answers. Embedding stays outside: a
store takes and returns vectors, never text, so swapping stores never touches Ollama.

Every adapter returns cosine similarity, so the refusal floor means the same thing
whichever store is behind it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LabelRecord:
    set_id: str
    slug: str
    version: int
    embed_model: str


@dataclass(frozen=True)
class StoredChunk:
    id: str  # {set_id}:{version}:{section}:{part}
    slug: str
    section_number: str | None
    is_boxed: bool
    header: str
    body: str
    vector: Sequence[float]


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    slug: str
    section_number: str | None
    is_boxed: bool
    header: str
    body: str
    similarity: float  # cosine similarity, the same scale in every adapter


class VectorStore(Protocol):
    async def ping(self) -> None: ...

    async def labels(self) -> dict[str, LabelRecord]: ...

    async def replace_label(
        self, label: LabelRecord, chunks: Sequence[StoredChunk]
    ) -> None: ...

    async def search(
        self, vector: Sequence[float], *, k: int, slugs: Sequence[str]
    ) -> list[Hit]: ...
