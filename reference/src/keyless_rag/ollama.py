"""Async httpx2 client for the Ollama server: embeddings now, cited answers later."""

from __future__ import annotations

from collections.abc import Sequence

import httpx2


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
