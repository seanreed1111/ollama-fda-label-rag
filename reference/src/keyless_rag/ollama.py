"""Async httpx2 client for the Ollama server: embeddings and cited answers.

Ollama has no native citations, so the answer model is asked for a reply in a fixed JSON
shape: Ollama's /api/chat takes a JSON schema in `format` and constrains the output to
it. Each sentence lists the paragraph IDs it rests on; code, not the model, then copies
the quoted text from what was sent.
"""

from __future__ import annotations

from collections.abc import Sequence

import httpx2
from pydantic import BaseModel, Field


class CitedSentence(BaseModel):
    text: str
    paragraph_ids: list[str] = Field(min_length=1)  # e.g. ["P2.3"]


class ModelReply(BaseModel):
    """The JSON shape Ollama constrains the answer model's output to.

    An empty list means the passages don't answer the question. There's no separate
    status field: a small model that has to pick "answered" or "refused" as its first
    token picks before it has written anything, and refuses too often.
    """

    sentences: list[CitedSentence] = Field(max_length=5)  # enforced by the schema


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 120.0,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx2.AsyncClient(
            base_url=base_url, timeout=timeout_seconds, transport=transport
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order. Ollama returns them L2-normalized."""
        response = await self._http.post(
            "/api/embed", json={"model": model, "input": list(texts), "truncate": True}
        )
        response.raise_for_status()
        return response.json()["embeddings"]

    async def cited_answer(
        self, model: str, messages: Sequence[dict[str, str]], *, num_ctx: int
    ) -> str:
        """The answer model's raw JSON reply, constrained to the ModelReply schema."""
        response = await self._http.post(
            "/api/chat",
            json={
                "model": model,
                "stream": False,
                # Qwen3.5 thinks by default; the JSON reply is the whole answer
                "think": False,
                "format": ModelReply.model_json_schema(),
                "options": {"temperature": 0, "num_ctx": num_ctx},
                "messages": list(messages),
            },
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
