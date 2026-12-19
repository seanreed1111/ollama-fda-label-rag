import logging

import httpx2
import pytest

from keyless_rag.indexer import IndexBuildError, build_index
from keyless_rag.settings import Settings
from keyless_rag.store import MemoryStore
from tests.conftest import EXAMPLOL
from tests.fakes import FakeEmbedder, FakeSource


async def test_first_build_indexes_and_second_finds_it_current(
    examplol_xml: bytes, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    store, source, embedder = MemoryStore(), FakeSource(examplol_xml), FakeEmbedder()
    first = await build_index(
        labels=[EXAMPLOL],
        store=store,
        source=source,
        embedder=embedder,
        settings=settings,
    )
    assert first.indexed == ["examplol"] and first.chunks > 0
    assert source.requests == [(EXAMPLOL.set_id, 27)]
    assert all(len(batch) <= settings.embed_batch_size for batch in embedder.calls)
    assert "boxed warning check passed" in caplog.text

    second = await build_index(
        labels=[EXAMPLOL],
        store=store,
        source=source,
        embedder=embedder,
        settings=settings,
    )
    assert second.current == ["examplol"] and second.indexed == []
    assert len(source.requests) == 1
    assert "index is current" in caplog.text


async def test_rebuilds_index_flag_rebuilds_a_current_index(
    examplol_xml: bytes, settings: Settings
) -> None:
    store, source = MemoryStore(), FakeSource(examplol_xml)
    deps = {"store": store, "source": source, "embedder": FakeEmbedder()}
    await build_index(labels=[EXAMPLOL], settings=settings, **deps)
    rebuild = settings.model_copy(update={"rebuilds_index": True})
    report = await build_index(labels=[EXAMPLOL], settings=rebuild, **deps)
    assert report.indexed == ["examplol"]


async def test_a_new_embedding_model_rebuilds(
    examplol_xml: bytes, settings: Settings
) -> None:
    store = MemoryStore()
    deps = {
        "store": store,
        "source": FakeSource(examplol_xml),
        "embedder": FakeEmbedder(),
    }
    await build_index(labels=[EXAMPLOL], settings=settings, **deps)
    other = settings.model_copy(update={"embed_model": "another-embed"})
    report = await build_index(labels=[EXAMPLOL], settings=other, **deps)
    assert report.indexed == ["examplol"]
    assert (await store.labels())["examplol"].embed_model == "another-embed"


async def test_boxed_warning_mismatch_stops_before_embedding(
    examplol_xml: bytes, settings: Settings
) -> None:
    wrong = EXAMPLOL.model_copy(update={"has_boxed_warning": False})
    embedder = FakeEmbedder()
    with pytest.raises(IndexBuildError, match="has_boxed_warning = false"):
        await build_index(
            labels=[wrong],
            store=MemoryStore(),
            source=FakeSource(examplol_xml),
            embedder=embedder,
            settings=settings,
        )
    assert embedder.calls == []


async def test_a_different_version_than_pinned_fails(
    examplol_xml: bytes, settings: Settings
) -> None:
    pinned_newer = EXAMPLOL.model_copy(update={"version": 28})
    with pytest.raises(IndexBuildError, match="version 28"):
        await build_index(
            labels=[pinned_newer],
            store=MemoryStore(),
            source=FakeSource(examplol_xml),
            embedder=FakeEmbedder(),
            settings=settings,
        )


async def test_wrong_vector_size_fails(examplol_xml: bytes, settings: Settings) -> None:
    with pytest.raises(IndexBuildError, match="dimensions"):
        await build_index(
            labels=[EXAMPLOL],
            store=MemoryStore(),
            source=FakeSource(examplol_xml),
            embedder=FakeEmbedder(dimensions=4),
            settings=settings,
        )


class FlakyEmbedder(FakeEmbedder):
    """Times out on the first request, then works."""

    def __init__(self) -> None:
        super().__init__()
        self.failures = 1

    async def embed(self, model: str, texts):  # type: ignore[override]
        if self.failures:
            self.failures -= 1
            raise httpx2.ReadTimeout("slow CPU")
        return await super().embed(model, texts)


async def test_a_timed_out_embedding_request_is_retried(
    examplol_xml: bytes, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("keyless_rag.indexer.asyncio.sleep", _no_sleep)
    report = await build_index(
        labels=[EXAMPLOL],
        store=MemoryStore(),
        source=FakeSource(examplol_xml),
        embedder=FlakyEmbedder(),
        settings=settings,
    )
    assert report.indexed == ["examplol"]


async def _no_sleep(_: float) -> None:
    return None
