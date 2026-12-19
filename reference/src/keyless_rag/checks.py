"""Checks a cited answer against the passages it cites before it is returned.

Copied and trimmed from seanreed1111/rag-drug-prescribing-info at commit f5f3ade (MIT):
src/drug_rag/answer/checks.py.

Every sentence must cite a paragraph that was sent. Every number in a sentence must
appear in the text of the paragraphs it cites (not their section headers, whose section
numbers would vouch for any small dose), and every one of the five
drugs it names must be named there or be the cited label's own drug. When a boxed
warning was retrieved for a drug the answer cites, the answer must cite it. The
answerer retries once with the problems spelled out, then refuses.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from keyless_rag.labels import LabelSpec

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SHOWN = 160


class ProblemKind(StrEnum):
    NO_CITATION = "no_citation"
    UNKNOWN_PARAGRAPH = "unknown_paragraph"
    NUMBER = "number"
    DRUG = "drug"
    BOXED_WARNING = "boxed_warning"


@dataclass(frozen=True)
class Problem:
    kind: ProblemKind
    detail: str = ""
    sentence: int | None = None  # index into the sentences; None for the whole answer


@dataclass(frozen=True)
class CheckedCitation:
    slug: str
    paragraph_id: str
    section: str
    quote: str
    is_boxed: bool


@dataclass(frozen=True)
class CheckedSentence:
    text: str
    citations: list[CheckedCitation]
    unknown_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BoxedPassage:
    """A retrieved boxed warning paragraph the answer may have to cite."""

    slug: str
    brand: str
    paragraph_id: str


def numbers(text: str) -> list[str]:
    """Numbers in the text, in order, without thousands separators."""
    found = (m.replace(",", "") for m in _NUMBER.findall(text))
    return list(dict.fromkeys(n.rstrip(".") for n in found))


class DrugMatcher:
    """Finds which of the five drugs a text names, by brand, generic or component."""

    def __init__(self, labels: Sequence[LabelSpec]) -> None:
        self._patterns: dict[str, re.Pattern[str]] = {}
        for label in labels:
            names = {label.brand, label.generic}
            names |= {part.strip() for part in re.split(r"/| and ", label.generic)}
            alternatives = "|".join(re.escape(n) for n in sorted(names, key=len) if n)
            self._patterns[label.slug] = re.compile(
                rf"\b(?:{alternatives})\b", re.IGNORECASE
            )

    def mentioned(self, text: str) -> set[str]:
        return {slug for slug, p in self._patterns.items() if p.search(text)}


def _sentence_problems(
    i: int, sentence: CheckedSentence, drugs: DrugMatcher
) -> list[Problem]:
    problems = [
        Problem(ProblemKind.UNKNOWN_PARAGRAPH, pid, sentence=i)
        for pid in sentence.unknown_ids
    ]
    if not sentence.citations:
        return [*problems, Problem(ProblemKind.NO_CITATION, sentence=i)]
    support = "\n".join(f"{c.section}\n{c.quote}" for c in sentence.citations)
    have = set(numbers("\n".join(c.quote for c in sentence.citations)))
    problems += [
        Problem(ProblemKind.NUMBER, n, sentence=i)
        for n in numbers(sentence.text)
        if n not in have
    ]
    allowed = drugs.mentioned(support) | {c.slug for c in sentence.citations}
    problems += [
        Problem(ProblemKind.DRUG, slug, sentence=i)
        for slug in sorted(drugs.mentioned(sentence.text) - allowed)
    ]
    return problems


def _boxed_warning_problems(
    sentences: Sequence[CheckedSentence], boxed: Sequence[BoxedPassage]
) -> list[Problem]:
    cited = {c.slug for s in sentences for c in s.citations}
    covered = {c.slug for s in sentences for c in s.citations if c.is_boxed}
    missing: dict[str, list[str]] = {}
    brands: dict[str, str] = {}
    for passage in boxed:
        if passage.slug in cited - covered:
            missing.setdefault(passage.slug, []).append(passage.paragraph_id)
            brands[passage.slug] = passage.brand
    return [
        Problem(ProblemKind.BOXED_WARNING, f"{brands[slug]}|{', '.join(ids)}")
        for slug, ids in missing.items()
    ]


def check_answer(
    sentences: Sequence[CheckedSentence],
    boxed: Sequence[BoxedPassage],
    drugs: DrugMatcher,
) -> list[Problem]:
    """Every problem with the answer; empty when it passes."""
    problems = [
        p
        for i, sentence in enumerate(sentences)
        for p in _sentence_problems(i, sentence, drugs)
    ]
    if not sentences:
        problems.append(Problem(ProblemKind.NO_CITATION, "the answer has no sentences"))
    return problems + _boxed_warning_problems(sentences, boxed)


def _quoted(text: str) -> str:
    return f'"{text if len(text) <= _SHOWN else text[: _SHOWN - 3] + "..."}"'


def describe(problem: Problem, sentences: Sequence[CheckedSentence]) -> str:
    """One line on the problem, for the retry request."""
    if problem.kind is ProblemKind.BOXED_WARNING:
        brand, ids = problem.detail.split("|", 1)
        return (
            f"The {brand} boxed warning ({ids}) is in the passages but wasn't cited. "
            "State it in your first sentence and cite it."
        )
    if problem.sentence is None:
        return "The answer has no sentences. Answer with cited sentences or refuse."
    which = f"The sentence {_quoted(sentences[problem.sentence].text)}"
    match problem.kind:
        case ProblemKind.NO_CITATION:
            return f"{which} cites no paragraph that was given."
        case ProblemKind.UNKNOWN_PARAGRAPH:
            return f"{which} cites {problem.detail}, which isn't one of the paragraphs."
        case ProblemKind.NUMBER:
            return f"{which} says {problem.detail}, which its cited paragraphs don't."
        case _:
            return f"{which} names {problem.detail}, which its cited paragraphs don't."


def feedback(problems: Sequence[Problem], sentences: Sequence[CheckedSentence]) -> str:
    """What to tell the model when its answer failed the checks."""
    lines = "\n".join(f"- {describe(p, sentences)}" for p in problems)
    return (
        "Your last answer failed these checks:\n"
        f"{lines}\n"
        "Answer again so that every sentence cites a paragraph that states it, with "
        "numbers and drug names written as the paragraph writes them. If the passages "
        "can't support an answer, reply with an empty list of sentences."
    )
