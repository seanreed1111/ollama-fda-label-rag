"""A VectorStore kept in plain Python dicts. Used by the tests; no containers needed."""

from __future__ import annotations

import math
from collections.abc import Sequence

from keyless_rag.store.base import Hit, LabelRecord, StoredChunk


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class MemoryStore:
    def __init__(self) -> None:
        self._labels: dict[str, LabelRecord] = {}
        self._chunks: dict[str, list[StoredChunk]] = {}

    async def ping(self) -> None:
        return None

    async def labels(self) -> dict[str, LabelRecord]:
        return dict(self._labels)

    async def replace_label(
        self, label: LabelRecord, chunks: Sequence[StoredChunk]
    ) -> None:
        for slug, record in list(self._labels.items()):
            if slug == label.slug or record.set_id == label.set_id:
                del self._labels[slug]
                self._chunks.pop(slug, None)
        self._labels[label.slug] = label
        self._chunks[label.slug] = list(chunks)

    async def search(
        self, vector: Sequence[float], *, k: int, slugs: Sequence[str]
    ) -> list[Hit]:
        hits = [
            Hit(
                chunk_id=c.id,
                slug=c.slug,
                section_number=c.section_number,
                is_boxed=c.is_boxed,
                header=c.header,
                body=c.body,
                similarity=cosine(vector, c.vector),
            )
            for slug in slugs
            for c in self._chunks.get(slug, [])
        ]
        hits.sort(key=lambda h: h.similarity, reverse=True)
        return hits[: max(k, 0)]
