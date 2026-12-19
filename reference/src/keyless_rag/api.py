"""The async FastAPI app.

/health says the process is up; /ready also checks the database.
"""

from __future__ import annotations

import psycopg
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from keyless_rag.settings import Settings

settings = Settings()
app = FastAPI(title="Keyless Drug Label RAG")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> JSONResponse:
    try:
        async with await psycopg.AsyncConnection.connect(
            settings.database_url, connect_timeout=3
        ) as conn:
            await conn.execute("SELECT 1")
    except psycopg.Error as exc:
        return JSONResponse(
            {"status": "not_ready", "reason": f"database: {type(exc).__name__}"},
            status_code=503,
        )
    return JSONResponse({"status": "ready"})
