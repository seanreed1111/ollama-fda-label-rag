"""`keyless-rag gate`: deterministic checks that CI fails on, run in the API container.

None of them depend on how well the answer model writes, so a failure here is a bug,
not model quality:
1. Index: every pinned label is stored at its pinned version with the configured
   embedding model, has chunks, and has a boxed warning chunk exactly when labels.toml
   says it should.
2. Retrieval: known questions find the expected passage, and search stays on the
   named drug. The embedding model and the index are fixed, so this is repeatable.
3. Citation pipeline: the real retrieval, prompt numbering, citation lookup, quote
   copying and checks run end to end with a stand-in answer model that cites the top
   paragraph. A correct pipeline must answer.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from keyless_rag.answer import QUERY_INSTRUCTION, Answerer, Embedder
from keyless_rag.labels import LabelSpec, load_labels
from keyless_rag.ollama import OllamaClient
from keyless_rag.settings import Settings
from keyless_rag.store import VectorStore
from keyless_rag.wiring import open_store

_PARAGRAPH = re.compile(r"^(P\d+\.\d+): (.*)$", re.MULTILINE)
_BOXED_PASSAGE = re.compile(r"^\[(P\d+)\] .*\(BOXED WARNING\)$", re.MULTILINE)


@dataclass(frozen=True)
class RetrievalCase:
    question: str
    slug: str
    top_header_contains: str | None = None


RETRIEVAL_CASES = (
    RetrievalCase(
        "What should I do if a patient on Eliquis misses a dose?",
        "eliquis",
        top_header_contains="Missed Dose",
    ),
    # Xarelto's label reads almost like Eliquis's: search must stay on Xarelto.
    RetrievalCase("What should I do if a patient on Xarelto misses a dose?", "xarelto"),
)


class StandInModel:
    """Cites the first paragraph of the top passage, and any boxed warning first.

    Each sentence is the cited paragraph's own text, so a correct pipeline must pass
    every check. Only the pipeline is under test, not a model.
    """

    async def cited_answer(
        self, model: str, messages: Sequence[dict[str, str]], *, num_ctx: int
    ) -> str:
        prompt = next(m["content"] for m in messages if m["role"] == "user")
        paragraphs = dict(_PARAGRAPH.findall(prompt))
        ids = [f"{p}.1" for p in _BOXED_PASSAGE.findall(prompt)] + ["P1.1"]
        ids = [pid for pid in dict.fromkeys(ids) if pid in paragraphs]
        sentences = [{"text": paragraphs[pid], "paragraph_ids": [pid]} for pid in ids]
        return json.dumps({"sentences": sentences})


async def check_index(
    store: VectorStore, labels: Sequence[LabelSpec], settings: Settings
) -> list[str]:
    problems: list[str] = []
    stored = await store.labels()
    for spec in labels:
        record = stored.get(spec.slug)
        if record is None:
            problems.append(f"{spec.brand}: not in the index")
            continue
        if (record.set_id, record.version) != (spec.set_id, spec.version):
            problems.append(
                f"{spec.brand}: stored version {record.version}, pinned {spec.version}"
            )
        if record.embed_model != settings.embed_model:
            problems.append(f"{spec.brand}: embedded with {record.embed_model}")
        # every chunk of the label: search with any vector and a large k
        hits = await store.search(
            [1.0] * settings.embed_dimensions, k=10_000, slugs=[spec.slug]
        )
        boxed = sum(h.is_boxed for h in hits)
        print(
            f"index: {spec.brand} version {record.version}, "
            f"{len(hits)} chunks, {boxed} boxed"
        )
        if not hits:
            problems.append(f"{spec.brand}: no chunks")
        if (boxed > 0) != spec.has_boxed_warning:
            problems.append(
                f"{spec.brand}: {boxed} boxed warning chunks, but labels.toml says "
                f"has_boxed_warning = {spec.has_boxed_warning}"
            )
    return problems


async def check_retrieval(
    store: VectorStore, ollama: Embedder, settings: Settings
) -> list[str]:
    problems: list[str] = []
    for case in RETRIEVAL_CASES:
        (vector,) = await ollama.embed(
            settings.embed_model, [QUERY_INSTRUCTION + case.question]
        )
        hits = await store.search(vector, k=settings.passages, slugs=[case.slug])
        top = hits[0] if hits else None
        print(
            f"retrieval: {case.question!r} -> "
            + (f"{top.header} ({top.similarity:.3f})" if top else "nothing")
        )
        if top is None or any(h.slug != case.slug for h in hits):
            problems.append(f"{case.question!r}: hits outside {case.slug} or none")
        elif case.top_header_contains and case.top_header_contains not in top.header:
            problems.append(f"{case.question!r}: top passage is {top.header!r}")
    return problems


async def check_pipeline(
    store: VectorStore,
    ollama: Embedder,
    labels: Sequence[LabelSpec],
    settings: Settings,
) -> list[str]:
    answerer = Answerer(
        store=store,
        embedder=ollama,
        model=StandInModel(),
        labels=labels,
        settings=settings,
    )
    eliquis = next(label for label in labels if label.slug == "eliquis")
    answer = await answerer.answer(RETRIEVAL_CASES[0].question)
    citations = [c for s in answer.sentences for c in s.citations]
    print(
        f"pipeline: {answer.status}, {len(answer.sentences)} sentences, "
        f"{len(citations)} citations"
    )
    if answer.status != "answered" or not citations:
        return [f"stand-in answer was {answer.status}: {answer.refusal}"]
    if any(c.set_id != eliquis.set_id or not c.quote for c in citations):
        return ["stand-in answer cites outside the Eliquis label or has an empty quote"]
    return []


async def run_gate(settings: Settings) -> int:
    labels = load_labels(settings.labels_file)
    ollama = OllamaClient(
        settings.ollama_url, timeout_seconds=settings.embed_timeout_seconds
    )
    try:
        async with open_store(settings) as store:
            problems = await check_index(store, labels, settings)
            problems += await check_retrieval(store, ollama, settings)
            problems += await check_pipeline(store, ollama, labels, settings)
    finally:
        await ollama.aclose()
    for problem in problems:
        print(f"GATE FAIL: {problem}")
    print("gate: passed" if not problems else f"gate: {len(problems)} problems")
    return 1 if problems else 0


def main() -> int:
    return asyncio.run(run_gate(Settings()))
