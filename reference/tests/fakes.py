"""Test doubles for Ollama and DailyMed. No network, no models."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

DIMENSIONS = 8


def fake_vector(text: str, dimensions: int = DIMENSIONS) -> list[float]:
    """A stable unit vector for a text: same text, same vector."""
    digest = hashlib.sha256(text.encode()).digest()
    raw = [b - 127.5 for b in digest[:dimensions]]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


class FakeEmbedder:
    def __init__(self, dimensions: int = DIMENSIONS) -> None:
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    async def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [fake_vector(t, self.dimensions) for t in texts]


class FakeSource:
    """Serves the same SPL XML for any requested label."""

    def __init__(self, xml: bytes) -> None:
        self.xml = xml
        self.requests: list[tuple[str, int]] = []

    async def fetch_label_xml(self, set_id: str, version: int) -> bytes:
        self.requests.append((set_id, version))
        return self.xml
