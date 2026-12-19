"""`keyless-rag index`: download the pinned labels, check, chunk, embed and store them.

Runs as a one-shot Compose job before the API starts. When every label is already in
the store at its pinned version, built with the same embedding model, it logs "index is
current" and exits in about a second. Every label is downloaded, parsed and checked
before anything is embedded, so a wrong labels.toml fails fast.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import httpx2

from keyless_rag.labels import LabelSpec
from keyless_rag.parse.chunk import chunk_label
from keyless_rag.parse.spl import ParsedLabel, parse_spl
from keyless_rag.settings import Settings
from keyless_rag.store import LabelRecord, StoredChunk, VectorStore

log = logging.getLogger("keyless_rag.indexer")


class IndexBuildError(RuntimeError):
    """The labels can't be indexed as pinned; nothing was embedded."""


class LabelSource(Protocol):
    async def fetch_label_xml(self, set_id: str, version: int) -> bytes: ...


class Embedder(Protocol):
    async def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass
class IndexReport:
    indexed: list[str] = field(default_factory=list)
    current: list[str] = field(default_factory=list)
    chunks: int = 0
    embed_seconds: float = 0.0


def _is_current(record: LabelRecord | None, spec: LabelSpec, embed_model: str) -> bool:
    return (
        record is not None
        and record.set_id == spec.set_id
        and record.version == spec.version
        and record.embed_model == embed_model
    )


def _check(spec: LabelSpec, label: ParsedLabel) -> list[str]:
    problems: list[str] = []
    if str(label.set_id) != spec.set_id or label.version != spec.version:
        problems.append(
            f"{spec.brand}: asked for {spec.set_id} version {spec.version}, "
            f"got {label.set_id} version {label.version}"
        )
    has_boxed = bool(label.boxed_warnings)
    if has_boxed != spec.has_boxed_warning:
        problems.append(
            f"{spec.brand}: labels.toml says has_boxed_warning = "
            f"{str(spec.has_boxed_warning).lower()}, but the label "
            f"{'has' if has_boxed else 'has no'} boxed warning section (LOINC 34066-1)"
        )
    else:
        log.info(
            "%s: boxed warning check passed (%s)",
            spec.brand,
            "has one" if has_boxed else "has none, as expected",
        )
    return problems


async def _embed_batch(
    embedder: Embedder, settings: Settings, texts: list[str]
) -> list[list[float]]:
    """One embedding request, retried when the model server times out or drops."""
    for attempt in range(1, settings.embed_retries + 1):
        try:
            return await embedder.embed(settings.embed_model, texts)
        except (httpx2.TimeoutException, httpx2.TransportError) as exc:
            if attempt == settings.embed_retries:
                raise IndexBuildError(
                    f"embedding failed {attempt} times: {type(exc).__name__}"
                ) from exc
            log.warning("embedding request failed (%s), retrying", type(exc).__name__)
            await asyncio.sleep(2 * attempt)
    raise AssertionError("unreachable")


async def _embed_all(
    embedder: Embedder, settings: Settings, brand: str, texts: list[str]
) -> list[list[float]]:
    vectors: list[list[float]] = []
    size = settings.embed_batch_size
    for start in range(0, len(texts), size):
        batch = await _embed_batch(embedder, settings, texts[start : start + size])
        for vector in batch:
            if len(vector) != settings.embed_dimensions:
                raise IndexBuildError(
                    f"{settings.embed_model} returned {len(vector)} dimensions, "
                    f"expected {settings.embed_dimensions}"
                )
        vectors.extend(batch)
        log.info("%s: embedded %d of %d chunks", brand, len(vectors), len(texts))
    return vectors


async def build_index(
    *,
    labels: Sequence[LabelSpec],
    store: VectorStore,
    source: LabelSource,
    embedder: Embedder,
    settings: Settings,
) -> IndexReport:
    report = IndexReport()
    existing = await store.labels()
    todo: list[LabelSpec] = []
    for spec in labels:
        current = _is_current(existing.get(spec.slug), spec, settings.embed_model)
        if current and not settings.rebuilds_index:
            report.current.append(spec.slug)
        else:
            todo.append(spec)
    if not todo:
        log.info("index is current: %d labels, nothing to do", len(report.current))
        return report

    parsed: list[tuple[LabelSpec, ParsedLabel]] = []
    problems: list[str] = []
    for spec in todo:
        xml = await source.fetch_label_xml(spec.set_id, spec.version)
        label = parse_spl(xml)
        problems += _check(spec, label)
        parsed.append((spec, label))
    if problems:
        raise IndexBuildError(
            "labels.toml and DailyMed disagree:\n" + "\n".join(problems)
        )

    for spec, label in parsed:
        chunks = chunk_label(
            label,
            slug=spec.slug,
            brand=spec.brand,
            generic=spec.generic,
            max_tokens=settings.max_chunk_tokens,
        )
        started = time.perf_counter()
        vectors = await _embed_all(
            embedder, settings, spec.brand, [c.text for c in chunks]
        )
        seconds = time.perf_counter() - started
        await store.replace_label(
            LabelRecord(spec.set_id, spec.slug, spec.version, settings.embed_model),
            [
                StoredChunk(
                    id=c.id,
                    slug=c.slug,
                    section_number=c.section_number,
                    is_boxed=c.is_boxed,
                    header=c.header,
                    body=c.body,
                    vector=v,
                )
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
        report.indexed.append(spec.slug)
        report.chunks += len(chunks)
        report.embed_seconds += seconds
        log.info(
            "%s: indexed version %d, %d chunks embedded in %.1fs",
            spec.brand,
            spec.version,
            len(chunks),
            seconds,
        )
    log.info(
        "index built: %d labels, %d chunks, %.1fs embedding",
        len(report.indexed),
        report.chunks,
        report.embed_seconds,
    )
    return report
