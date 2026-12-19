"""One contract for every VectorStore adapter.

The same cases run against MemoryStore on every pytest run, and against PgvectorStore
when KEYLESS_RAG_TEST_DATABASE_URL points at a Postgres with pgvector (CI starts one
from compose.test.yaml). A new adapter is done when it passes this file unchanged.

The pgvector cases use their own database, keyless_rag_contract_test, created next to
the one in the URL, so they never touch a real index.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from keyless_rag.store import LabelRecord, MemoryStore, StoredChunk, VectorStore
from tests.fakes import DIMENSIONS, fake_vector

TEST_DB = "keyless_rag_contract_test"


async def _fresh_test_database(url: str) -> str:
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        await conn.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        await conn.execute(f"CREATE DATABASE {TEST_DB}")
    return make_conninfo(url, dbname=TEST_DB)


@pytest.fixture(params=["memory", "pgvector"])
async def store(request: pytest.FixtureRequest) -> AsyncGenerator[VectorStore]:
    if request.param == "memory":
        yield MemoryStore()
        return
    url = os.environ.get("KEYLESS_RAG_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set KEYLESS_RAG_TEST_DATABASE_URL to run the pgvector contract")
    from keyless_rag.store.pgvector import PgvectorStore

    pg = await PgvectorStore.open(
        await _fresh_test_database(url), dimensions=DIMENSIONS
    )
    try:
        yield pg
    finally:
        await pg.close()


def label(slug: str, version: int = 1, model: str = "m") -> LabelRecord:
    return LabelRecord(
        set_id=f"set-{slug}", slug=slug, version=version, embed_model=model
    )


def chunk(slug: str, n: int, version: int = 1, boxed: bool = False) -> StoredChunk:
    body = f"{slug} chunk {n} v{version}"
    return StoredChunk(
        id=f"set-{slug}:{version}:s{n}:1",
        slug=slug,
        section_number=str(n),
        is_boxed=boxed,
        header=f"{slug.title()} > {n}",
        body=body,
        vector=fake_vector(body),
    )


async def test_replace_a_label_and_read_it_back(store: VectorStore) -> None:
    await store.replace_label(label("eliquis", model="qwen"), [chunk("eliquis", 1)])
    assert await store.labels() == {"eliquis": label("eliquis", model="qwen")}


async def test_replacing_again_leaves_no_old_chunks(store: VectorStore) -> None:
    await store.replace_label(
        label("eliquis", 1), [chunk("eliquis", n, 1) for n in range(3)]
    )
    await store.replace_label(label("eliquis", 2), [chunk("eliquis", 0, 2)])
    hits = await store.search(fake_vector("anything"), k=10, slugs=["eliquis"])
    assert [h.chunk_id for h in hits] == ["set-eliquis:2:s0:1"]
    assert (await store.labels())["eliquis"].version == 2


async def test_search_never_returns_another_drugs_chunks(store: VectorStore) -> None:
    await store.replace_label(label("eliquis"), [chunk("eliquis", n) for n in range(3)])
    await store.replace_label(label("xarelto"), [chunk("xarelto", n) for n in range(3)])
    target = chunk("xarelto", 1).vector  # the best match lives in Xarelto
    hits = await store.search(target, k=10, slugs=["eliquis"])
    assert hits and {h.slug for h in hits} == {"eliquis"}


async def test_results_sorted_by_cosine_similarity(store: VectorStore) -> None:
    chunks = [chunk("eliquis", n) for n in range(5)]
    await store.replace_label(label("eliquis"), chunks)
    hits = await store.search(fake_vector("query"), k=5, slugs=["eliquis"])
    sims = [h.similarity for h in hits]
    assert sims == sorted(sims, reverse=True)
    assert all(-1.0001 <= s <= 1.0001 for s in sims)


async def test_an_identical_vector_scores_about_one(store: VectorStore) -> None:
    target = chunk("eliquis", 2, boxed=True)
    await store.replace_label(label("eliquis"), [chunk("eliquis", 1), target])
    (best, *_) = await store.search(target.vector, k=2, slugs=["eliquis"])
    assert best.chunk_id == target.id
    assert best.similarity == pytest.approx(1.0, abs=1e-5)
    assert best.is_boxed is True
    assert (best.header, best.body, best.section_number) == (
        target.header,
        target.body,
        target.section_number,
    )


async def test_k_limits_results_and_searches_several_drugs(store: VectorStore) -> None:
    await store.replace_label(label("eliquis"), [chunk("eliquis", n) for n in range(3)])
    await store.replace_label(label("xarelto"), [chunk("xarelto", n) for n in range(3)])
    hits = await store.search(fake_vector("q"), k=4, slugs=["eliquis", "xarelto"])
    assert len(hits) == 4
    assert await store.search(fake_vector("q"), k=4, slugs=["ozempic"]) == []


async def test_ping_answers(store: VectorStore) -> None:
    await store.ping()
