"""`keyless-rag smoke`: ask the running API every question in evals/smoke.yaml.

Each question says whether it should be answered or refused. An answered one passes
when every sentence cites a passage, every citation is from an expected drug, and (when
the question lists sections) at least one citation comes from one of them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import httpx2
import yaml
from pydantic import BaseModel


class SmokeQuestion(BaseModel):
    id: str
    question: str
    expect: Literal["answered", "refused"]
    drugs: list[str] = []
    sections_any: list[str] = []


class SmokeSet(BaseModel):
    min_pass: int
    questions: list[SmokeQuestion]


def judge(q: SmokeQuestion, reply: dict) -> str | None:
    """None when the reply passes, otherwise why it doesn't."""
    status = reply.get("status")
    if status != q.expect:
        return f"expected {q.expect}, got {status} ({reply.get('refusal')})"
    if q.expect == "refused":
        return None
    sentences = reply.get("sentences") or []
    if not sentences:
        return "answered with no sentences"
    citations = [c for s in sentences for c in s.get("citations", [])]
    if any(not s.get("citations") for s in sentences):
        return "a sentence has no citation"
    wrong = sorted({c["slug"] for c in citations} - set(q.drugs))
    if q.drugs and wrong:
        return f"cites other drugs: {wrong}"
    if q.sections_any and not any(
        name.lower() in c["section"].lower()
        for c in citations
        for name in q.sections_any
    ):
        return f"no citation from {q.sections_any}"
    return None


def run_smoke(
    base_url: str,
    path: Path,
    *,
    report: Path | None = None,
    timeout_seconds: float = 900.0,
) -> int:
    """Ask every question; with a report path, also write a Markdown table and the
    raw replies (report path with .json) for the CI summary and artifact."""
    smoke = SmokeSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    passed = 0
    rows: list[str] = []
    replies: dict[str, dict] = {}
    with httpx2.Client(base_url=base_url, timeout=timeout_seconds) as client:
        for q in smoke.questions:
            started = time.perf_counter()
            reply = client.post("/ask", json={"question": q.question}).json()
            seconds = time.perf_counter() - started
            problem = judge(q, reply)
            passed += problem is None
            verdict = "PASS" if problem is None else f"FAIL: {problem}"
            print(f"{q.id:<28} {seconds:6.1f}s  {verdict}", flush=True)
            rows.append(f"| {q.id} | {seconds:.0f} s | {verdict.replace('|', '/')} |")
            replies[q.id] = reply
    summary = f"{passed}/{len(smoke.questions)} passed (need {smoke.min_pass})"
    print(summary)
    if report is not None:
        table = "\n".join(["| Question | Time | Result |", "|---|---|---|", *rows])
        report.write_text(f"{table}\n\n{summary}\n", encoding="utf-8")
        report.with_suffix(".json").write_text(json.dumps(replies, indent=2))
    return 0 if passed >= smoke.min_pass else 1
