"""The async FastAPI app: /ask answers questions with cited sentences.

/health says the process is up. /ready also checks the store answers, holds labels, and
that they were embedded with the model this API will embed questions with: vectors from
two different models can't be compared.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager

import httpx2
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from keyless_rag.answer import Answer, Answerer
from keyless_rag.labels import load_labels
from keyless_rag.ollama import OllamaClient
from keyless_rag.settings import Settings
from keyless_rag.store import VectorStore
from keyless_rag.wiring import open_store

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logging.getLogger("httpx2").setLevel(logging.WARNING)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def _not_ready(reason: str) -> JSONResponse:
    return JSONResponse({"status": "not_ready", "reason": reason}, status_code=503)


def create_app(config: Settings | None = None) -> FastAPI:
    settings = config or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        async with AsyncExitStack() as stack:
            store = await stack.enter_async_context(open_store(settings))
            ollama = OllamaClient(
                settings.ollama_url, timeout_seconds=settings.request_deadline_seconds
            )
            stack.push_async_callback(ollama.aclose)
            app.state.store = store
            app.state.answerer = Answerer(
                store=store,
                embedder=ollama,
                model=ollama,
                labels=load_labels(settings.labels_file),
                settings=settings,
            )
            yield

    app = FastAPI(title="Keyless Drug Label RAG", lifespan=lifespan)
    app.state.settings = settings

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        store: VectorStore = request.app.state.store
        try:
            await store.ping()
            labels = await store.labels()
        except Exception as exc:  # any store failure means "not ready", with a reason
            return _not_ready(f"store: {type(exc).__name__}")
        if not labels:
            return _not_ready("no labels indexed yet")
        wrong = sorted(
            s for s, r in labels.items() if r.embed_model != settings.embed_model
        )
        if wrong:
            return _not_ready(
                f"labels {wrong} were embedded with another model; "
                "rerun the indexer with KEYLESS_RAG_REBUILDS_INDEX=true"
            )
        return JSONResponse({"status": "ready", "labels": len(labels)})

    @app.get("/labels")
    async def labels(request: Request) -> list[dict[str, str | int]]:
        store: VectorStore = request.app.state.store
        records = await store.labels()
        return [
            {"slug": r.slug, "set_id": r.set_id, "version": r.version}
            for r in sorted(records.values(), key=lambda r: r.slug)
        ]

    @app.post("/ask", response_model=Answer)
    async def ask(body: Question, request: Request) -> Answer | JSONResponse:
        answerer: Answerer = request.app.state.answerer
        try:
            async with asyncio.timeout(settings.request_deadline_seconds):
                return await answerer.answer(body.question)
        except TimeoutError:
            return JSONResponse(
                Answer(
                    status="refused",
                    refusal=(
                        f"No answer within {settings.request_deadline_seconds:.0f} "
                        "seconds; the model server may still be loading."
                    ),
                ).model_dump(),
                status_code=504,
            )
        except httpx2.HTTPError as exc:
            return JSONResponse(
                {"status": "error", "detail": f"model server: {type(exc).__name__}"},
                status_code=503,
            )

    return app


app = create_app()
