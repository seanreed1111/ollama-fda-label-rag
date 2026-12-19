"""Answer a question from the label passages, with a citation on every sentence.

The running example, "What should I do if a patient on Eliquis misses a dose?":
1. Find which of the five drugs the question names (Eliquis). None named: refuse.
2. Embed the question and search only that drug's chunks.
3. No passage at or above the similarity floor: refuse.
4. Number each passage's paragraphs (P1.1, P1.2, ...) and ask the answer model for
   sentences that each list the paragraph IDs they rest on, in a fixed JSON shape.
5. Copy each cited paragraph's text from what was sent; never trust the model's quotes.
6. Run the checks. A failure gets one retry with the problems named, then a refusal.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

from keyless_rag.checks import (
    BoxedPassage,
    CheckedCitation,
    CheckedSentence,
    DrugMatcher,
    check_answer,
    feedback,
)
from keyless_rag.labels import LabelSpec
from keyless_rag.ollama import ModelReply
from keyless_rag.settings import Settings
from keyless_rag.store import Hit, VectorStore

log = logging.getLogger("keyless_rag.answer")

# Qwen3-Embedding is trained with an instruction on the query side only; label chunks
# are embedded as they are.
QUERY_INSTRUCTION = (
    "Instruct: Given a question about a prescription drug, retrieve the drug label "
    "passages that answer it\nQuery: "
)

SYSTEM_PROMPT = """\
You answer questions about FDA drug labels using only the numbered label paragraphs \
you are given. Reply in the required JSON shape.

Rules:
- Each sentence states one fact and lists the IDs of the paragraphs that state it, \
such as ["P1.2"]. Cite only IDs that appear in the passages.
- Write numbers, doses and drug names exactly as the cited paragraph writes them.
- Add nothing that the cited paragraphs don't say. No advice of your own.
- If a passage is marked BOXED WARNING, your first sentence states that warning and \
cites it.
- Answer only what the question asks, in at most 5 short sentences.
- If the paragraphs don't answer the question, reply with an empty list of sentences."""


EMPTY_REPLY_NUDGE = (
    "Read the paragraphs again. If any paragraph answers the question, answer with "
    "cited sentences. If none does, reply with an empty list again."
)


class Citation(BaseModel):
    slug: str
    brand: str
    set_id: str
    version: int
    section: str
    paragraph_id: str
    quote: str
    is_boxed_warning: bool


class AnswerSentence(BaseModel):
    text: str
    citations: list[Citation]


class Answer(BaseModel):
    status: Literal["answered", "refused"]
    sentences: list[AnswerSentence] = []
    refusal: str | None = None
    drugs: list[str] = []
    attempts: int = 0
    timings: dict[str, float] = {}


class Embedder(Protocol):
    async def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]: ...


class AnswerModel(Protocol):
    async def cited_answer(
        self, model: str, messages: Sequence[dict[str, str]], *, num_ctx: int
    ) -> str: ...


@dataclass(frozen=True)
class Paragraph:
    hit: Hit
    paragraph_id: str
    text: str


def number_passages(hits: Sequence[Hit]) -> tuple[str, dict[str, Paragraph]]:
    """The passages as prompt text, and every paragraph by its ID."""
    blocks: list[str] = []
    paragraphs: dict[str, Paragraph] = {}
    for i, hit in enumerate(hits, start=1):
        marker = " (BOXED WARNING)" if hit.is_boxed else ""
        lines = [f"[P{i}] {hit.header}{marker}"]
        for j, text in enumerate(p for p in hit.body.split("\n\n") if p.strip()):
            pid = f"P{i}.{j + 1}"
            paragraphs[pid] = Paragraph(hit, pid, text)
            lines.append(f"{pid}: {text}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), paragraphs


def _lookup(raw_id: str, paragraphs: dict[str, Paragraph]) -> list[str]:
    """Paragraph IDs a cited ID stands for: "P1.2" itself, or "P1" for all of P1's.

    Small models sometimes cite the passage instead of one of its paragraphs, and
    sometimes keep the brackets ("[P1.2]"); both still point at text that was sent.
    """
    pid = raw_id.strip().strip("[]").strip().upper()
    if pid in paragraphs:
        return [pid]
    return [p for p in paragraphs if p.startswith(f"{pid}.")] if "." not in pid else []


class Answerer:
    def __init__(
        self,
        *,
        store: VectorStore,
        embedder: Embedder,
        model: AnswerModel,
        labels: Sequence[LabelSpec],
        settings: Settings,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._model = model
        self._settings = settings
        self._labels = {label.slug: label for label in labels}
        self._drugs = DrugMatcher(labels)

    def _refuse(
        self,
        reason: str,
        *,
        drugs: Sequence[str] = (),
        attempts: int = 0,
        timings: dict[str, float] | None = None,
    ) -> Answer:
        return Answer(
            status="refused",
            refusal=reason,
            drugs=list(drugs),
            attempts=attempts,
            timings=timings or {},
        )

    async def _retrieve(self, question: str, slugs: list[str]) -> list[Hit]:
        (vector,) = await self._embedder.embed(
            self._settings.embed_model, [QUERY_INSTRUCTION + question]
        )
        per_drug = max(1, self._settings.passages // len(slugs))
        hits: list[Hit] = []
        for slug in slugs:
            hits += await self._store.search(vector, k=per_drug, slugs=[slug])
        hits.sort(key=lambda h: h.similarity, reverse=True)
        return hits

    def _resolve(
        self, reply: ModelReply, paragraphs: dict[str, Paragraph]
    ) -> list[CheckedSentence]:
        sentences: list[CheckedSentence] = []
        for s in reply.sentences:
            citations: list[CheckedCitation] = []
            unknown: list[str] = []
            for raw_id in dict.fromkeys(s.paragraph_ids):
                found = _lookup(raw_id, paragraphs)
                if not found:
                    unknown.append(raw_id)
                for pid in found:
                    citations.append(
                        CheckedCitation(
                            slug=paragraphs[pid].hit.slug,
                            paragraph_id=pid,
                            section=paragraphs[pid].hit.header,
                            quote=paragraphs[pid].text,
                            is_boxed=paragraphs[pid].hit.is_boxed,
                        )
                    )
            sentences.append(CheckedSentence(s.text.strip(), citations, unknown))
        return sentences

    def _citation(self, c: CheckedCitation) -> Citation:
        label = self._labels[c.slug]
        return Citation(
            slug=c.slug,
            brand=label.brand,
            set_id=label.set_id,
            version=label.version,
            section=c.section,
            paragraph_id=c.paragraph_id,
            quote=c.quote,
            is_boxed_warning=c.is_boxed,
        )

    async def answer(self, question: str) -> Answer:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        slugs = sorted(self._drugs.mentioned(question))
        if not slugs:
            names = ", ".join(label.brand for label in self._labels.values())
            return self._refuse(
                f"I can only answer questions about these labels: {names}. "
                "Your question names none of them."
            )
        brands = " and ".join(self._labels[s].brand for s in slugs)

        hits = await self._retrieve(question, slugs)
        timings["retrieve_seconds"] = round(time.perf_counter() - started, 3)
        best = hits[0].similarity if hits else 0.0
        hits = [h for h in hits if h.similarity >= self._settings.similarity_floor]
        log.info(
            "retrieved %d passages for %s, best similarity %.3f", len(hits), slugs, best
        )
        if not hits:
            return self._refuse(
                f"The {brands} label doesn't answer this, so I won't guess.",
                drugs=slugs,
                timings=timings,
            )

        passages, paragraphs = number_passages(hits)
        boxed = [
            BoxedPassage(p.hit.slug, self._labels[p.hit.slug].brand, pid)
            for pid, p in paragraphs.items()
            if p.hit.is_boxed
        ]
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question: {question}\n\nPassages:\n{passages}",
            },
        ]
        if self._settings.logs_prompts:
            log.info("prompt: %s", messages[1]["content"])

        answer_started = time.perf_counter()
        for attempt in (1, 2):
            raw = await self._model.cited_answer(
                self._settings.answer_model, messages, num_ctx=self._settings.num_ctx
            )
            try:
                reply = ModelReply.model_validate_json(raw)
            except ValidationError:
                log.info("attempt %d: reply did not match the JSON shape", attempt)
                messages += [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": "That reply wasn't valid JSON in the required "
                        "shape. Answer again.",
                    },
                ]
                continue
            if self._settings.logs_prompts:
                log.info("attempt %d reply: %s", attempt, raw)
            if not reply.sentences and attempt == 1:
                # Small models give up too readily. One more look; the checks still
                # stand between whatever comes back and the reply.
                messages += [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": EMPTY_REPLY_NUDGE},
                ]
                continue
            if not reply.sentences:
                timings["answer_seconds"] = round(
                    time.perf_counter() - answer_started, 3
                )
                return self._refuse(
                    f"The {brands} label doesn't answer this, so I won't guess.",
                    drugs=slugs,
                    attempts=attempt,
                    timings=timings,
                )
            sentences = self._resolve(reply, paragraphs)
            problems = check_answer(sentences, boxed, self._drugs)
            log.info(
                "attempt %d: %d sentences, %d problems",
                attempt,
                len(sentences),
                len(problems),
            )
            if not problems:
                timings["answer_seconds"] = round(
                    time.perf_counter() - answer_started, 3
                )
                timings["total_seconds"] = round(time.perf_counter() - started, 3)
                return Answer(
                    status="answered",
                    sentences=[
                        AnswerSentence(
                            text=s.text,
                            citations=[self._citation(c) for c in s.citations],
                        )
                        for s in sentences
                    ],
                    drugs=slugs,
                    attempts=attempt,
                    timings=timings,
                )
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": feedback(problems, sentences)},
            ]
        timings["answer_seconds"] = round(time.perf_counter() - answer_started, 3)
        return self._refuse(
            "I couldn't write an answer where every sentence is backed by the label, "
            "so I won't guess.",
            drugs=slugs,
            attempts=2,
            timings=timings,
        )
