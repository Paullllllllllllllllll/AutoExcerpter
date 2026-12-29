"""Check which summaries reach the store, renderer and candidate review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autoexcerpter.common.sqlite import read_rows
from autoexcerpter.output.store import DATABASE_NAME
from tests.characterization.adapter import run_tool
from tests.characterization.fakes import (
    SUMMARY,
    TRANSCRIPTION,
    USAGE,
    FakeLLM,
    Injection,
)
from tests.characterization.inputs import make_pdf

VERIFY = ("--verify-summary",)
CORRECTION = "The chapters trace changes in prices, wages and diets."
CHECKS = Injection(
    text=json.dumps(
        {
            "checks": [
                {"action": "keep", "replacement": None},
                {"action": "correct", "replacement": CORRECTION},
            ]
        }
    )
)


def _summary_unit(database: Path) -> dict[str, Any]:
    return next(row for row in read_rows(database, "units") if row["kind"] == SUMMARY)


def test_resuming_a_failed_check_publishes_only_verified_bullets(
    tmp_path: Path, fake_llm: FakeLLM
) -> None:
    pdf = make_pdf(tmp_path / "in" / "doc.pdf", pages=1)
    draft = fake_llm.page(0).summary
    fake_llm.inject(0, SUMMARY, 2, Injection(refusal="Cannot verify."))
    result = run_tool(pdf, root=tmp_path, llm=fake_llm, extra=VERIFY)
    assert result.exit_code == 1, result.stderr
    database = result.output_dir / DATABASE_NAME
    failed = _summary_unit(database)
    assert failed["status"] == "failed"
    assert failed["error_type"] == "refusal"
    assert failed["provenance"] is None
    (stored,) = read_rows(database, "summaries")
    assert draft["bullet_points"][1] not in stored["bullet_points"]
    output = result.paths("doc").summary_md.read_text(encoding="utf-8")
    assert "Summary verification stopped" in output
    assert all(bullet not in output for bullet in draft["bullet_points"])

    fake_llm.reset_records()
    fake_llm.inject(0, SUMMARY, 2, CHECKS)
    resumed = run_tool(pdf, root=tmp_path, llm=fake_llm, extra=VERIFY)
    assert resumed.exit_code == 0, resumed.stderr
    assert resumed.calls(TRANSCRIPTION) == []
    formats = [
        call["kwargs"]["text"]["format"]["name"] for call in resumed.calls(SUMMARY)
    ]
    assert formats == ["article_page_summary", "summary_verification"]
    assert resumed.summary is not None
    unit = _summary_unit(database)
    assert unit["status"] == "done"
    assert unit["attempts"] == 2
    attempts = [
        row
        for row in read_rows(database, "responses")
        if row["kind"] == SUMMARY and row["run_id"] == unit["run_id"]
    ]
    assert [row["role"] for row in attempts] == ["summary", "verification"]
    assert unit["response_id"] == attempts[0]["response_id"]
    assert json.loads(unit["provenance"]) == {"summary_verified": True}
    usage = json.loads(unit["usage"])
    assert usage == resumed.summary["usage"]["summary"]
    assert usage["total_tokens"] == 2 * USAGE[SUMMARY]["total_tokens"]
    (stored,) = read_rows(database, "summaries")
    assert json.loads(stored["bullet_points"]) == [
        draft["bullet_points"][0],
        CORRECTION,
    ]
    assert json.loads(stored["page_references"]) == draft["references"]
    output = resumed.paths("doc").summary_md.read_text(encoding="utf-8")
    assert CORRECTION in output
    assert draft["bullet_points"][1] not in output
    artifacts = {row["kind"]: row["text"] for row in read_rows(database, "artifacts")}
    prompts = fake_llm.system_prompts_for(SUMMARY)
    assert artifacts["summary_verification_prompt"] == prompts[1]
    for run in read_rows(database, "runs"):
        assert json.loads(run["spec"])["summary.verify"]["value"] is True


def test_failed_redo_leaves_no_candidate_and_preserves_the_stored_summary(
    tmp_path: Path, fake_llm: FakeLLM
) -> None:
    pdf = make_pdf(tmp_path / "in" / "doc.pdf", pages=1)
    first = run_tool(pdf, root=tmp_path, llm=fake_llm)
    assert first.exit_code == 0
    database = first.output_dir / DATABASE_NAME
    stored = read_rows(database, "summaries")
    fake_llm.reset_records()
    skipped = run_tool(pdf, root=tmp_path, llm=fake_llm, extra=VERIFY)
    assert skipped.exit_code == 0 and skipped.calls() == []
    redo = (*VERIFY, "--redo", "summary", "--pages", "1-1")
    fake_llm.inject(0, SUMMARY, 2, Injection(refusal="Cannot verify."))
    failed = run_tool(pdf, root=tmp_path, llm=fake_llm, extra=redo)
    assert failed.exit_code == 1
    assert read_rows(database, "page_candidates") == []
    fake_llm.reset_records()
    fake_llm.inject(0, SUMMARY, 2, CHECKS)
    checked = run_tool(pdf, root=tmp_path, llm=fake_llm, extra=redo)
    assert checked.exit_code == 0, checked.stderr
    assert checked.calls(TRANSCRIPTION) == []
    (row,) = read_rows(database, "page_candidates")
    candidate = json.loads(row["candidate"])
    assert json.loads(candidate["summary"]["provenance"])["summary_verified"]
    assert CORRECTION in json.loads(candidate["bullets"]["bullet_points"])
    assert read_rows(database, "summaries") == stored
