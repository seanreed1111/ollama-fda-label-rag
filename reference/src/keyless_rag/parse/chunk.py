"""Turn parsed label sections into chunks ready to embed.

Copied and trimmed from seanreed1111/rag-drug-prescribing-info at commit f5f3ade (MIT):
src/drug_rag/parse/chunk.py. The cap drops from about 1,500 tokens to about 800, so a
CPU model reads less per question.

One chunk per section, with a header naming the drug and the section, so both the
embedding and the answer model know where the words come from::

    Eliquis (apixaban) > 5 WARNINGS AND PRECAUTIONS > 5.1 Bleeding Risk

Only sections over ``max_tokens`` are split, on block boundaries (paragraphs, list
items, whole tables). A table is never split, even when it alone is over the limit.
"""

from __future__ import annotations

from dataclasses import dataclass

from keyless_rag.parse.spl import LabelSection, ParsedLabel

DEFAULT_MAX_TOKENS = 800
_CHARS_PER_TOKEN = 4  # rough English average; good enough to decide when to split


@dataclass(frozen=True)
class Chunk:
    id: str  # {set_id}:{version}:{section_id}:{part}
    slug: str
    section_number: str | None
    is_boxed: bool
    header: str
    body: str

    @property
    def text(self) -> str:
        """What gets embedded: the header, then the body."""
        return f"{self.header}\n\n{self.body}"


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // _CHARS_PER_TOKEN)


def context_header(brand: str, generic: str, section: LabelSection) -> str:
    return " > ".join((f"{brand} ({generic})", *section.path))


def split_blocks(text: str, max_tokens: int) -> list[str]:
    if estimate_tokens(text) <= max_tokens:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    for block in text.split("\n\n"):
        candidate = "\n\n".join((*current, block))
        if current and estimate_tokens(candidate) > max_tokens:
            parts.append("\n\n".join(current))
            current = [block]
        else:
            current.append(block)
    if current:
        parts.append("\n\n".join(current))
    return parts


def chunk_label(
    label: ParsedLabel,
    *,
    slug: str,
    brand: str,
    generic: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in label.sections:
        header = context_header(brand, generic, section)
        for part, body in enumerate(split_blocks(section.text, max_tokens), start=1):
            chunks.append(
                Chunk(
                    id=f"{label.set_id}:{label.version}:{section.section_id}:{part}",
                    slug=slug,
                    section_number=section.number,
                    is_boxed=section.is_boxed_warning,
                    header=header,
                    body=body,
                )
            )
    return chunks
