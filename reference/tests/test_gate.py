import pytest

from keyless_rag.gate import check_index, check_pipeline
from keyless_rag.indexer import build_index
from keyless_rag.settings import Settings
from keyless_rag.store import MemoryStore
from tests.conftest import EXAMPLOL
from tests.fakes import FakeEmbedder, FakeSource


@pytest.fixture
async def indexed(examplol_xml: bytes, settings: Settings) -> MemoryStore:
    store = MemoryStore()
    await build_index(
        labels=[EXAMPLOL],
        store=store,
        source=FakeSource(examplol_xml),
        embedder=FakeEmbedder(),
        settings=settings,
    )
    return store


async def test_index_check_passes_on_a_good_index(
    indexed: MemoryStore, settings: Settings
) -> None:
    assert await check_index(indexed, [EXAMPLOL], settings) == []


async def test_index_check_catches_a_wrong_boxed_flag_and_a_missing_label(
    indexed: MemoryStore, settings: Settings
) -> None:
    wrong = EXAMPLOL.model_copy(update={"has_boxed_warning": False})
    missing = EXAMPLOL.model_copy(update={"slug": "other", "brand": "Other"})
    problems = await check_index(indexed, [wrong, missing], settings)
    assert any("boxed warning chunks" in p for p in problems)
    assert "Other: not in the index" in problems


async def test_the_stand_in_model_makes_a_correct_pipeline_answer(
    examplol_xml: bytes, settings: Settings
) -> None:
    # Examplol indexed under the Eliquis name, so the gate's question finds it.
    eliquis = EXAMPLOL.model_copy(
        update={"slug": "eliquis", "brand": "Eliquis", "generic": "apixaban"}
    )
    store = MemoryStore()
    await build_index(
        labels=[eliquis],
        store=store,
        source=FakeSource(examplol_xml),
        embedder=FakeEmbedder(),
        settings=settings,
    )
    open_floor = settings.model_copy(update={"similarity_floor": -1.0})
    assert await check_pipeline(store, FakeEmbedder(), [eliquis], open_floor) == []


async def test_the_pipeline_check_fails_when_nothing_is_retrieved(
    settings: Settings,
) -> None:
    eliquis = EXAMPLOL.model_copy(update={"slug": "eliquis", "brand": "Eliquis"})
    problems = await check_pipeline(MemoryStore(), FakeEmbedder(), [eliquis], settings)
    assert problems and "refused" in problems[0]
