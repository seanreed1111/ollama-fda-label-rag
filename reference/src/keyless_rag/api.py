"""The async FastAPI app.

/health says the process is up. /ready also checks the store answers, holds labels, and
that they were embedded with the model this API will embed questions with: vectors from
two different models can't be compared.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from keyless_rag.settings import Settings
from keyless_rag.store import VectorStore
from keyless_rag.wiring import open_store


def _not_ready(reason: str) -> JSONResponse:
    return JSONResponse({"status": "not_ready", "reason": reason}, status_code=503)


def create_app(config: Settings | None = None) -> FastAPI:
    settings = config or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        async with AsyncExitStack() as stack:
            app.state.store = await stack.enter_async_context(open_store(settings))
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

    return app


app = create_app()
