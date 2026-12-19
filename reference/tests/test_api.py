import httpx2
from fastapi import FastAPI

from keyless_rag.answer import Answer
from keyless_rag.api import create_app
from keyless_rag.settings import Settings
from keyless_rag.store import LabelRecord, MemoryStore


def client(app: FastAPI) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://t"
    )


def app_with(store: MemoryStore, settings: Settings) -> FastAPI:
    app = create_app(settings)
    app.state.store = store  # the lifespan isn't run by ASGITransport
    return app


async def test_health(settings: Settings) -> None:
    async with client(app_with(MemoryStore(), settings)) as c:
        assert (await c.get("/health")).json() == {"status": "ok"}


async def test_not_ready_with_an_empty_index(settings: Settings) -> None:
    async with client(app_with(MemoryStore(), settings)) as c:
        response = await c.get("/ready")
    assert response.status_code == 503
    assert response.json()["reason"] == "no labels indexed yet"


async def test_not_ready_when_labels_used_another_embedding_model(
    settings: Settings,
) -> None:
    store = MemoryStore()
    await store.replace_label(LabelRecord("s", "eliquis", 39, "other-model"), [])
    async with client(app_with(store, settings)) as c:
        response = await c.get("/ready")
    assert response.status_code == 503
    assert "another model" in response.json()["reason"]


async def test_ready_and_labels(settings: Settings) -> None:
    store = MemoryStore()
    await store.replace_label(LabelRecord("s", "eliquis", 39, settings.embed_model), [])
    async with client(app_with(store, settings)) as c:
        assert (await c.get("/ready")).json() == {"status": "ready", "labels": 1}
        assert (await c.get("/labels")).json() == [
            {"slug": "eliquis", "set_id": "s", "version": 39}
        ]


class CannedAnswerer:
    async def answer(self, question: str) -> Answer:
        return Answer(status="refused", refusal=f"canned: {question}")


async def test_ask_returns_the_answer(settings: Settings) -> None:
    app = app_with(MemoryStore(), settings)
    app.state.answerer = CannedAnswerer()
    async with client(app) as c:
        response = await c.post("/ask", json={"question": "Eliquis?"})
        too_short = await c.post("/ask", json={"question": "?"})
    assert response.json()["refusal"] == "canned: Eliquis?"
    assert too_short.status_code == 422
