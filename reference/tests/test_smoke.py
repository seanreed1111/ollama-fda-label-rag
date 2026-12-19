from pathlib import Path

import yaml

from keyless_rag.settings import Settings
from keyless_rag.smoke import SmokeQuestion, SmokeSet, judge


def q(**kw: object) -> SmokeQuestion:
    base = {"id": "x", "question": "q", "expect": "answered", "drugs": ["eliquis"]}
    return SmokeQuestion.model_validate(base | kw)


def cited(slug: str, section: str = "Eliquis > 2 DOSAGE AND ADMINISTRATION") -> dict:
    return {
        "status": "answered",
        "sentences": [{"text": "t", "citations": [{"slug": slug, "section": section}]}],
    }


def test_judge() -> None:
    assert judge(q(), cited("eliquis")) is None
    assert "other drugs" in (judge(q(), cited("xarelto")) or "")
    assert judge(q(sections_any=["dosage"]), cited("eliquis")) is None
    assert "no citation from" in (
        judge(q(sections_any=["WARNING"]), cited("eliquis")) or ""
    )
    assert judge(q(expect="refused"), {"status": "refused"}) is None
    assert "expected answered" in (judge(q(), {"status": "refused"}) or "")


def test_the_smoke_set_file_is_valid() -> None:
    path = Path(__file__).parents[1] / "evals" / "smoke.yaml"
    smoke = SmokeSet.model_validate(yaml.safe_load(path.read_text()))
    assert len(smoke.questions) == 10
    slugs = {label for qn in smoke.questions for label in qn.drugs}
    assert slugs <= {"eliquis", "xarelto", "ozempic", "jardiance", "biktarvy"}
    assert Settings().passages == 4
