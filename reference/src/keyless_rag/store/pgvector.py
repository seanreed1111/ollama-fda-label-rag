"""The default VectorStore: Postgres with pgvector, exact cosine search.

Chunks, label versions and the embedding model each label was built with sit in one
database. A label is replaced in one transaction, so a crash never leaves half a label.
No vector index yet: a few hundred chunks scan in milliseconds.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector_async
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from keyless_rag.store.base import Hit, LabelRecord, StoredChunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS labels (
    set_id        text PRIMARY KEY,
    slug          text NOT NULL UNIQUE,
    version       integer NOT NULL,
    embed_model   text NOT NULL,
    indexed_at    timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS chunks (
    id             text PRIMARY KEY,
    set_id         text NOT NULL REFERENCES labels ON DELETE CASCADE,
    section_number text,
    is_boxed       boolean NOT NULL,
    header         text NOT NULL,
    body           text NOT NULL,
    embedding      vector({dimensions}) NOT NULL
);
"""

_SEARCH = """
SELECT c.id, l.slug, c.section_number, c.is_boxed, c.header, c.body,
       1 - (c.embedding <=> %(v)s) AS similarity
FROM chunks c JOIN labels l USING (set_id)
WHERE l.slug = ANY(%(slugs)s)
ORDER BY c.embedding <=> %(v)s
LIMIT %(k)s
"""


async def _configure(conn: psycopg.AsyncConnection[Any]) -> None:
    await register_vector_async(conn)


class PgvectorStore:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    @classmethod
    async def open(cls, url: str, *, dimensions: int) -> PgvectorStore:
        """Connect, and create the extension and tables if they're missing."""
        async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            schema = sql.SQL(_SCHEMA).format(dimensions=sql.Literal(int(dimensions)))
            await conn.execute(schema)
        pool = AsyncConnectionPool(
            url, min_size=1, max_size=4, open=False, configure=_configure
        )
        await pool.open(wait=True, timeout=30)
        return cls(pool)

    async def close(self) -> None:
        await self._pool.close()

    async def ping(self) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("SELECT 1")

    async def labels(self) -> dict[str, LabelRecord]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT set_id, slug, version, embed_model FROM labels"
            )
            rows = await cur.fetchall()
        return {
            slug: LabelRecord(set_id, slug, version, model)
            for set_id, slug, version, model in rows
        }

    async def replace_label(
        self, label: LabelRecord, chunks: Sequence[StoredChunk]
    ) -> None:
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(
                "DELETE FROM labels WHERE slug = %s OR set_id = %s",
                (label.slug, label.set_id),
            )
            await conn.execute(
                "INSERT INTO labels (set_id, slug, version, embed_model) "
                "VALUES (%s, %s, %s, %s)",
                (label.set_id, label.slug, label.version, label.embed_model),
            )
            async with conn.cursor() as cur:
                await cur.executemany(
                    "INSERT INTO chunks (id, set_id, section_number, is_boxed, header, "
                    "body, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    [
                        (
                            c.id,
                            label.set_id,
                            c.section_number,
                            c.is_boxed,
                            c.header,
                            c.body,
                            Vector(list(c.vector)),
                        )
                        for c in chunks
                    ],
                )

    async def search(
        self, vector: Sequence[float], *, k: int, slugs: Sequence[str]
    ) -> list[Hit]:
        if k <= 0 or not slugs:
            return []
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                _SEARCH, {"v": Vector(list(vector)), "slugs": list(slugs), "k": k}
            )
            rows = await cur.fetchall()
        return [
            Hit(
                chunk_id=row[0],
                slug=row[1],
                section_number=row[2],
                is_boxed=row[3],
                header=row[4],
                body=row[5],
                similarity=float(row[6]),
            )
            for row in rows
        ]
