from keyless_rag.checks import (
    BoxedPassage,
    CheckedCitation,
    CheckedSentence,
    DrugMatcher,
    ProblemKind,
    check_answer,
    feedback,
    numbers,
)
from keyless_rag.labels import load_labels
from keyless_rag.settings import Settings

DRUGS = DrugMatcher(load_labels(Settings().labels_file))


def cite(quote: str, slug: str = "eliquis", boxed: bool = False) -> CheckedCitation:
    return CheckedCitation(slug, "P1.1", "Eliquis (apixaban) > 2 DOSAGE", quote, boxed)


def kinds(
    sentences: list[CheckedSentence], boxed: list[BoxedPassage] | None = None
) -> list[str]:
    return [p.kind for p in check_answer(sentences, boxed or [], DRUGS)]


def test_numbers_ignore_thousands_separators() -> None:
    assert numbers("Take 2.5 mg twice daily, 1,000 mg max.") == ["2.5", "1000"]


def test_drug_matcher_finds_brands_generics_and_components() -> None:
    assert DRUGS.mentioned("apixaban and XARELTO") == {"eliquis", "xarelto"}
    assert DRUGS.mentioned("contains emtricitabine") == {"biktarvy"}
    assert DRUGS.mentioned("Lipitor") == set()


def test_a_supported_sentence_passes() -> None:
    s = CheckedSentence(
        "Take 5 mg twice daily.", [cite("The dose is 5 mg twice daily.")]
    )
    assert kinds([s]) == []


def test_unsupported_number_and_missing_citation() -> None:
    bad_number = CheckedSentence("Take 10 mg.", [cite("The dose is 5 mg.")])
    no_cite = CheckedSentence("Take it with food.", [])
    assert kinds([bad_number, no_cite]) == [ProblemKind.NUMBER, ProblemKind.NO_CITATION]


def test_unknown_paragraph_is_a_problem() -> None:
    s = CheckedSentence("Take it.", [cite("Take it.")], unknown_ids=["P9.9"])
    assert kinds([s]) == [ProblemKind.UNKNOWN_PARAGRAPH]


def test_naming_another_drug_needs_support() -> None:
    s = CheckedSentence("Unlike Xarelto, take it twice.", [cite("Take it twice.")])
    assert kinds([s]) == [ProblemKind.DRUG]


def test_a_retrieved_boxed_warning_must_be_cited() -> None:
    s = CheckedSentence("Take it twice.", [cite("Take it twice.")])
    boxed = [BoxedPassage("eliquis", "Eliquis", "P2.1")]
    problems = check_answer([s], boxed, DRUGS)
    assert [p.kind for p in problems] == [ProblemKind.BOXED_WARNING]
    assert "Eliquis boxed warning (P2.1)" in feedback(problems, [s])
    covered = CheckedSentence(
        "Stopping early raises risk.", [cite("Stopping early raises risk.", boxed=True)]
    )
    assert kinds([covered, s], boxed) == []


def test_boxed_warning_of_an_uncited_drug_is_not_required() -> None:
    s = CheckedSentence("Take it twice.", [cite("Take it twice.")])
    assert kinds([s], [BoxedPassage("xarelto", "Xarelto", "P3.1")]) == []


def test_a_section_number_in_the_header_does_not_support_a_dose() -> None:
    # Header "Eliquis (apixaban) > 2 DOSAGE" has a 2; the paragraph has none.
    s = CheckedSentence(
        "Do not take 2 doses at once.", [cite("The dose should not be doubled.")]
    )
    assert kinds([s]) == [ProblemKind.NUMBER]
