import json
from collections.abc import Sequence

from keyless_rag.answer import Answerer, number_passages
from keyless_rag.labels import load_labels
from keyless_rag.settings import Settings
from keyless_rag.store import Hit, LabelRecord, MemoryStore, StoredChunk
from tests.fakes import FakeEmbedder, fake_vector

LABELS = load_labels(Settings().labels_file)
ELIQUIS = next(label for label in LABELS if label.slug == "eliquis")

MISSED_DOSE = (
    "If a dose of ELIQUIS is not taken at the scheduled time, the dose should be "
    "taken as soon as possible on the same day and twice-daily administration "
    "should be resumed."
)
BOXED = (
    "Premature discontinuation of any oral anticoagulant increases the risk of "
    "thrombotic events."
)


class ScriptedModel:
    """Returns the scripted replies in order and records what it was sent."""

    def __init__(self, *replies: dict) -> None:
        self.replies = [json.dumps(r) for r in replies]
        self.calls: list[list[dict[str, str]]] = []

    async def cited_answer(
        self, model: str, messages: Sequence[dict[str, str]], *, num_ctx: int
    ) -> str:
        self.calls.append(list(messages))
        return self.replies.pop(0)


class QuestionAwareEmbedder(FakeEmbedder):
    """Embeds any question exactly like the missed-dose chunk, so it ranks first."""

    async def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [fake_vector(MISSED_DOSE if "Query:" in t else t) for t in texts]


def stored(
    id_: str, body: str, slug: str = "eliquis", boxed: bool = False
) -> StoredChunk:
    return StoredChunk(
        id=id_,
        slug=slug,
        section_number="2.3",
        is_boxed=boxed,
        header=f"{slug.title()} > 2 DOSAGE AND ADMINISTRATION > 2.3 Missed Dose",
        body=body,
        vector=fake_vector(body),
    )


async def make_answerer(
    model: ScriptedModel, *, boxed: bool = False, floor: float = -1.0
) -> Answerer:
    store = MemoryStore()
    chunks = [stored("e:1", MISSED_DOSE)]
    if boxed:
        chunks.append(stored("e:0", BOXED, boxed=True))
    await store.replace_label(
        LabelRecord(ELIQUIS.set_id, "eliquis", 39, "fake-embed"), chunks
    )
    settings = Settings(embed_model="fake-embed", similarity_floor=floor, passages=4)
    return Answerer(
        store=store,
        embedder=QuestionAwareEmbedder(),
        model=model,
        labels=LABELS,
        settings=settings,
    )


def reply(*sentences: tuple[str, list[str]]) -> dict:
    return {"sentences": [{"text": t, "paragraph_ids": ids} for t, ids in sentences]}


def test_paragraphs_are_numbered_per_passage() -> None:
    hit = Hit("c", "eliquis", "2.3", False, "Eliquis > 2.3", "First.\n\nSecond.", 0.9)
    text, paragraphs = number_passages([hit])
    assert text == "[P1] Eliquis > 2.3\nP1.1: First.\nP1.2: Second."
    assert paragraphs["P1.2"].text == "Second."


async def test_the_running_example_is_answered_with_copied_quotes() -> None:
    model = ScriptedModel(
        reply(("Take the missed dose as soon as possible on the same day.", ["P1.1"]))
    )
    answerer = await make_answerer(model)
    answer = await answerer.answer(
        "What should I do if a patient on Eliquis misses a dose?"
    )
    assert answer.status == "answered"
    (sentence,) = answer.sentences
    (citation,) = sentence.citations
    assert (
        citation.quote == MISSED_DOSE
    )  # copied from what was sent, not from the model
    assert citation.set_id == ELIQUIS.set_id and citation.version == 39
    assert answer.attempts == 1


async def test_a_failed_check_gets_one_retry_naming_the_problem() -> None:
    model = ScriptedModel(
        reply(("Take 3 doses at once.", ["P1.1"])),
        reply(("Take it as soon as possible on the same day.", ["P1.1"])),
    )
    answer = await (await make_answerer(model)).answer("Eliquis missed dose?")
    assert answer.status == "answered" and answer.attempts == 2
    assert "says 3, which its cited paragraphs don't" in model.calls[1][-1]["content"]


async def test_two_failures_refuse() -> None:
    bad = reply(("Take 3 doses at once.", ["P1.1"]))
    answer = await (await make_answerer(ScriptedModel(bad, bad))).answer(
        "Eliquis missed dose?"
    )
    assert answer.status == "refused" and answer.attempts == 2


async def test_a_retrieved_boxed_warning_must_be_cited() -> None:
    model = ScriptedModel(
        reply(("Take it as soon as possible on the same day.", ["P1.1"])),
        reply(
            ("Stopping early increases the risk of thrombotic events.", ["P2.1"]),
            ("Take it as soon as possible on the same day.", ["P1.1"]),
        ),
    )
    answer = await (await make_answerer(model, boxed=True)).answer(
        "Eliquis missed dose?"
    )
    assert answer.status == "answered" and answer.attempts == 2
    assert answer.sentences[0].citations[0].is_boxed_warning
    assert "(BOXED WARNING)" in model.calls[0][1]["content"]


async def test_no_named_drug_is_refused_without_calling_the_model() -> None:
    model = ScriptedModel()
    answer = await (await make_answerer(model)).answer(
        "What is the usual dose of Lipitor?"
    )
    assert answer.status == "refused" and "names none of them" in (answer.refusal or "")
    assert model.calls == []


async def test_nothing_above_the_floor_is_refused() -> None:
    model = ScriptedModel()
    answer = await (await make_answerer(model, floor=1.5)).answer(
        "Eliquis missed dose?"
    )
    assert answer.status == "refused" and model.calls == []


async def test_no_sentences_twice_means_not_in_the_labels() -> None:
    model = ScriptedModel(reply(), reply())
    answer = await (await make_answerer(model)).answer("What does Eliquis cost?")
    assert answer.status == "refused"


async def test_a_reply_outside_the_schema_gets_one_retry() -> None:
    model = ScriptedModel(
        {"oops": True},
        reply(("Take it as soon as possible on the same day.", ["P1.1"])),
    )
    answer = await (await make_answerer(model)).answer("Eliquis missed dose?")
    assert answer.status == "answered" and answer.attempts == 2


async def test_a_passage_level_or_bracketed_citation_still_resolves() -> None:
    model = ScriptedModel(
        reply(("Take it as soon as possible on the same day.", ["P1"])),
    )
    answer = await (await make_answerer(model)).answer("Eliquis missed dose?")
    assert answer.status == "answered" and answer.attempts == 1
    assert answer.sentences[0].citations[0].paragraph_id == "P1.1"


def test_lookup_forms() -> None:
    from keyless_rag.answer import _lookup

    hit = Hit("c", "eliquis", "2.3", False, "Eliquis > 2.3", "A.\n\nB.", 0.9)
    _, paragraphs = number_passages([hit])
    assert _lookup("P1.2", paragraphs) == ["P1.2"]
    assert _lookup("[p1.1]", paragraphs) == ["P1.1"]
    assert _lookup("P1", paragraphs) == ["P1.1", "P1.2"]
    assert _lookup("P2", paragraphs) == []
    assert _lookup("P1.9", paragraphs) == []


async def test_an_empty_first_reply_gets_one_more_look() -> None:
    model = ScriptedModel(
        reply(), reply(("Take it as soon as possible on the same day.", ["P1.1"]))
    )
    answer = await (await make_answerer(model)).answer("Eliquis missed dose?")
    assert answer.status == "answered" and answer.attempts == 2
    assert "Read the paragraphs again" in model.calls[1][-1]["content"]
