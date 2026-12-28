"""Redoing single pages: ``run --redo`` and the candidates subcommand.

Two PDFs of four pages are run with offline managers into ``out/``. A redo of
some pages of ``doc`` must leave every row and file as it is, an acceptance
must change the named pages alone, and a restoration must bring back the old
rows. The comparisons read whole tables, so any other change fails them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import autoexcerpter.pipeline.managers as managers_module
import autoexcerpter.run as core
from autoexcerpter import __main__ as entry
from autoexcerpter.common.retry import RunStopped
from autoexcerpter.output.candidates import IndexRow, _merge
from autoexcerpter.output.store import DATABASE_NAME, open_store
from tests.conftest import make_settings, make_spec

MakePdf = Callable[..., Path]
Rows = dict[str, list[dict[str, Any]]]

SHARED = "Smith, J. (2020). A Title Cited on Every Page. Oxford: Press."
TABLES = {
    "units": ("doc_id", "kind", "idx"),
    "summaries": ("doc_id", "idx"),
    "responses": ("response_id",),
    "documents": ("doc_id",),
    "outputs": ("doc_id", "path"),
    "artifacts": ("sha256",),
    "notes": ("note_id",),
}
LEASE = ("lease_run_id", "lease_until", "lease_generation")


class Models:
    """Offline transcription and summary managers with a version per call."""

    def __init__(self) -> None:
        self.version = "old"
        self.omit_references = False
        self.fail: set[int] = set()
        self.stop_at: int | None = None
        self.read: list[int] = []
        self.summarized: list[int] = []

    async def transcribe(self, payload: Any) -> dict[str, Any]:
        self.read.append(payload.number)
        if payload.number in self.fail:
            return {"transcription": "[failed]", "error": "no answer"}
        return {
            "transcription": f"{self.version} text of page {payload.number}.",
            "processing_time": 0.01,
        }

    async def summarize(self, transcription: str, page: int) -> dict[str, Any]:
        self.summarized.append(page)
        if page == self.stop_at:
            raise RunStopped("the provider stopped")
        own = f"Author{page}, A. (19{page:02d}). {self.version.title()} Book {page}."
        return {
            "page": page,
            "page_information": {
                "page_number_integer": page,
                "page_number_type": "arabic",
                "page_types": ["content"],
            },
            "bullet_points": [f"{self.version} point of: {transcription.strip()}"],
            "references": []
            if self.omit_references
            else [
                {"citation": SHARED, "is_partial": False},
                {"citation": own, "is_partial": False},
            ],
        }


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> Models:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    fake = Models()
    transcriber, summarizer = MagicMock(), MagicMock()
    transcriber.transcribe_payload = AsyncMock(side_effect=fake.transcribe)
    summarizer.generate_summary = AsyncMock(side_effect=fake.summarize)
    for name, manager in (
        ("TranscriptionManager", transcriber),
        ("SummaryManager", summarizer),
    ):
        monkeypatch.setattr(managers_module, name, MagicMock(return_value=manager))
    return fake


@pytest.fixture
def out(
    tmp_path: Path,
    make_pdf: MakePdf,
    models: Models,
    mock_image_processing: dict[str, Any],
) -> Path:
    """Run ``doc.pdf`` and ``other.pdf`` into ``out/`` with the old models."""
    (tmp_path / "in").mkdir()
    make_pdf("in/doc.pdf", num_pages=4)
    make_pdf("in/other.pdf", num_pages=4)
    folder = tmp_path / "out"
    spec = make_spec(tmp_path / "in", output=folder, all=True, openalex=False)
    assert asyncio.run(core.run(core.plan(spec, make_settings()))).complete == 2
    with sqlite3.connect(folder / DATABASE_NAME) as connection:
        # The odd spacing shows whether an untouched value is written again.
        connection.execute(
            "UPDATE citations SET doi = '10.1/x', metadata = '{\"title\":  1.50}'"
        )
    connection.close()
    models.version = "new"
    models.read.clear()
    models.summarized.clear()
    return folder


def _plan(out: Path, redo: str, pages: str, **flags: Any) -> core.RunPlan:
    spec = make_spec(
        out.parent / "in" / "doc.pdf",
        output=out,
        openalex=False,
        redo=redo,
        pages=pages,
        **flags,
    )
    return core.plan(spec, make_settings())


def _redo(out: Path, redo: str, pages: str, **flags: Any) -> core.RunResult:
    return asyncio.run(core.run(_plan(out, redo, pages, **flags)))


def _rows(out: Path) -> Rows:
    """Return every row of the tables, the lease columns left out."""
    connection = sqlite3.connect(out / DATABASE_NAME)
    connection.row_factory = sqlite3.Row
    try:
        found = {
            table: [
                {k: v for k, v in dict(row).items() if k not in LEASE}
                for row in connection.execute(
                    f"SELECT * FROM {table} ORDER BY {', '.join(keys)}"
                )
            ]
            for table, keys in TABLES.items()
        }
        found["citations"] = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM citations ORDER BY doc_id, position"
            )
        ]
        return found
    finally:
        connection.close()


def _files(out: Path) -> dict[str, bytes]:
    return {
        path.name: path.read_bytes()
        for path in out.iterdir()
        if DATABASE_NAME not in path.name
    }


def _changed(before: Rows, after: Rows, table: str) -> list[tuple[Any, ...]]:
    """Return the keys of the rows of *table* that differ, are new or gone."""
    keys = TABLES[table]
    old, new = (
        {tuple(row[key] for key in keys): row for row in rows[table]}
        for rows in (before, after)
    )
    return sorted(
        key for key in old.keys() | new.keys() if old.get(key) != new.get(key)
    )


def _main(
    capsys: pytest.CaptureFixture[str], out: Path, *argv: str
) -> tuple[int, dict[str, Any]]:
    code = entry.main(
        ["candidates", "--input", str(out), "--files", "doc.pdf", *argv, "--json"]
    )
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _doc_id(out: Path) -> int:
    rows = _rows(out)["documents"]
    return int(next(row["doc_id"] for row in rows if row["name"] == "doc"))


@pytest.mark.parametrize(
    ("redo", "read"), [("summary", []), ("page", [2, 4])], ids=["summary", "page"]
)
def test_a_redo_adds_candidates_and_leaves_rows_and_files_as_they_are(
    out: Path,
    models: Models,
    capsys: pytest.CaptureFixture[str],
    redo: str,
    read: list[int],
) -> None:
    rows, files = _rows(out), _files(out)

    result = _redo(out, redo, "2,4")

    assert (result.exit_code, result.complete) == (0, 1)
    assert [item.candidates for item in result.items] == [(2, 4)]
    assert sorted(models.read) == read
    assert sorted(models.summarized) == [2, 4]
    after = _rows(out)
    assert {t: _changed(rows, after, t) for t in TABLES} == dict.fromkeys(TABLES, [])
    assert after["citations"] == rows["citations"]
    assert _files(out) == files

    code, listed = _main(capsys, out)
    assert code == 0
    assert [(c["page"], c["kind"], c["status"]) for c in listed["candidates"]] == [
        (2, redo, "open"),
        (4, redo, "open"),
    ]
    first = listed["candidates"][0]
    text = "new" if redo == "page" else "old"
    assert first["stored"]["bullet_points"] == ["old point of: old text of page 2."]
    assert first["candidate"]["bullet_points"] == [
        f"new point of: {text} text of page 2."
    ]


@pytest.mark.parametrize("redo", ["summary", "page"])
def test_accepting_changes_the_named_pages_alone_and_restoring_undoes_it(
    out: Path, capsys: pytest.CaptureFixture[str], redo: str
) -> None:
    rows, files = _rows(out), _files(out)
    _redo(out, redo, "2,4")
    doc = _doc_id(out)

    code, summary = _main(capsys, out, "--pages", "2,4", "--accept")

    assert (code, summary["refused"], summary["warnings"]) == (0, [], [])
    accepted = _rows(out)
    kinds = ["summary"] if redo == "summary" else ["summary", "transcription"]
    assert _changed(rows, accepted, "units") == [
        (doc, kind, idx) for kind in kinds for idx in (1, 3)
    ]
    assert _changed(rows, accepted, "summaries") == [(doc, 1), (doc, 3)]
    assert _changed(rows, accepted, "documents") == [(doc,)]
    for table in ("responses", "artifacts", "notes"):
        assert _changed(rows, accepted, table) == []

    new = _files(out)
    changed = {name for name in files if new[name] != files[name]}
    assert changed <= {name for name in files if name.startswith("doc_")}
    markdown = new["doc_summary.md"].decode("utf-8")
    assert markdown.count("new point of") == 2
    assert markdown.count("old point of") == 2
    lines = [
        (old, line)
        for old, line in zip(
            files["doc_transcription.md"].decode("utf-8").splitlines(),
            new["doc_transcription.md"].decode("utf-8").splitlines(),
            strict=True,
        )
        if old != line and "text of page" in (old + line)
    ]
    assert len(lines) == (0 if redo == "summary" else 2)

    code, summary = _main(capsys, out, "--pages", "2,4", "--restore")

    assert (code, summary["refused"]) == (0, [])
    restored = _rows(out)
    for table in ("units", "summaries"):
        assert _changed(rows, restored, table) == []
    assert restored["citations"] == rows["citations"]
    assert "new point" not in _files(out)["doc_summary.md"].decode("utf-8")


def test_the_citation_index_changes_only_for_the_accepted_pages(
    out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _rows(out)["citations"]
    _redo(out, "summary", "2-2")
    assert _main(capsys, out, "--pages", "2-2", "--accept")[0] == 0

    after = _rows(out)["citations"]
    old = {(row["doc_id"], row["text"]): row for row in before}
    new = {(row["doc_id"], row["text"]): row for row in after}
    gone, added = old.keys() - new.keys(), new.keys() - old.keys()
    assert [text for _, text in gone] == ["Author2, A. (1902). Old Book 2."]
    assert [text for _, text in added] == ["Author2, A. (1902). New Book 2."]
    assert all(new[key] == old[key] for key in old.keys() & new.keys())
    assert [row["position"] for row in after] == [row["position"] for row in before]


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("only_page_citing", [False, True])
def test_restore_distinguishes_an_emptied_index_from_a_disabled_one(
    out: Path,
    models: Models,
    capsys: pytest.CaptureFixture[str],
    disabled: bool,
    only_page_citing: bool,
) -> None:
    doc_id = _doc_id(out)
    with sqlite3.connect(out / DATABASE_NAME) as connection:
        if only_page_citing:
            connection.execute(
                "UPDATE summaries SET page_references = NULL "
                "WHERE doc_id = ? AND idx != 1",
                (doc_id,),
            )
        if disabled:
            connection.execute("DELETE FROM citations WHERE doc_id = ?", (doc_id,))
        else:
            # A partial index contains only the work cited on page two.
            connection.execute(
                "DELETE FROM citations WHERE doc_id = ? AND text NOT LIKE 'Author2,%'",
                (doc_id,),
            )
            connection.execute(
                "UPDATE citations SET position = 1 WHERE doc_id = ?", (doc_id,)
            )
    connection.close()
    original = _rows(out)["citations"]
    models.omit_references = True
    _redo(out, "summary", "2-2")
    assert _main(capsys, out, "--pages", "2-2", "--accept")[0] == 0
    assert not any(row["doc_id"] == doc_id for row in _rows(out)["citations"])
    assert _main(capsys, out, "--pages", "2-2", "--restore")[0] == 0
    assert _rows(out)["citations"] == original


def test_redo_refuses_a_schema_change_even_when_all_pages_are_selected(
    out: Path,
) -> None:
    with sqlite3.connect(out / DATABASE_NAME) as connection:
        connection.execute(
            "UPDATE runs SET spec = json_set(spec, '$.summary_schema_sha256.value', "
            "'earlier')"
        )
    connection.close()
    plan = _plan(out, "summary", "1-4")
    assert not plan.to_process
    assert "summary schema changed" in plan.refused[0].reason


def test_redo_refuses_an_empty_page_selection(out: Path) -> None:
    plan = _plan(out, "summary", "5-5")
    assert not plan.to_process
    assert "--pages" in plan.refused[0].reason


def _index(*rows: tuple[str, str]) -> dict[str, IndexRow]:
    return {text: IndexRow(text, pages, 0) for text, pages in rows}


def test_a_citation_row_that_does_not_match_the_old_summaries_is_left() -> None:
    stored = [
        IndexRow("A", "1-3", 0, "10.1/a"),
        IndexRow("B", "2", 0, "10.1/b"),
        IndexRow("D", "4", 0, "10.1/d"),
    ]
    before = _index(("A", "1"), ("B", "2"), ("D", "4"))
    after = _index(("B", "2, 5"), ("C", "5"), ("D", "4"))

    change, rows = _merge(stored, before, after, None)

    assert change.unsettled == 1
    assert change.previous == (stored[1],)
    assert rows == [
        stored[0],
        IndexRow("B", "2, 5", 0, "10.1/b"),
        IndexRow("C", "5", 0),
        stored[2],
    ]


def test_an_open_candidate_is_kept_until_it_is_rejected(
    out: Path, models: Models, capsys: pytest.CaptureFixture[str]
) -> None:
    rows, files = _rows(out), _files(out)
    _redo(out, "summary", "2-2")
    again = _plan(out, "summary", "2,3")
    assert [item.redo.pages for item in again.to_process if item.redo] == [(2,)]
    assert any("page(s) 2 have an open candidate" in text for text in again.warnings)
    held = _plan(out, "summary", "2-2")
    assert (held.to_process, len(held.skipped)) == ((), 1)
    assert not held.has_work

    code, summary = _main(capsys, out, "--pages", "1,2", "--reject")

    assert code == 1
    assert summary["refused"] == [
        {"document": "doc", "page": 1, "reason": "no open candidate"}
    ]
    assert [item["page"] for item in summary["candidates"]] == [2]
    after = _rows(out)
    assert {t: _changed(rows, after, t) for t in TABLES} == dict.fromkeys(TABLES, [])
    assert _files(out) == files
    assert _plan(out, "summary", "2-2").has_work


def test_a_changed_input_is_refused_by_the_redo_and_by_the_acceptance(
    out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _redo(out, "summary", "2-2")
    pdf = out.parent / "in" / "doc.pdf"
    pdf.write_bytes(pdf.read_bytes() + b"\n% changed")
    rows, files = _rows(out), _files(out)

    refused = _plan(out, "page", "3-3")
    assert not refused.to_process
    assert "SHA-256 differs" in refused.refused[0].reason
    assert _redo(out, "page", "3-3").exit_code == 1

    code, summary = _main(capsys, out, "--pages", "2-2", "--accept")
    assert code == 1
    assert "no longer has the stored SHA-256" in summary["refused"][0]["reason"]
    after = _rows(out)
    assert {t: _changed(rows, after, t) for t in TABLES} == dict.fromkeys(TABLES, [])
    assert _files(out) == files


def test_a_page_that_changed_since_is_neither_accepted_nor_restored(
    out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def edit() -> None:
        with sqlite3.connect(out / DATABASE_NAME) as connection:
            connection.execute(
                "UPDATE summaries SET bullet_points = '[]' "
                "WHERE doc_id = ? AND idx = 1",
                (_doc_id(out),),
            )
        connection.close()

    _redo(out, "summary", "2,3")
    edit()
    code, summary = _main(capsys, out, "--pages", "2,3", "--accept")
    assert code == 1
    assert [item["page"] for item in summary["candidates"]] == [3]
    assert [item["page"] for item in summary["refused"]] == [2]
    assert "changed after its candidate was made" in summary["refused"][0]["reason"]

    assert _main(capsys, out, "--pages", "2-2", "--reject")[0] == 0
    _redo(out, "summary", "2-2")
    assert _main(capsys, out, "--pages", "2-2", "--accept")[0] == 0
    edit()
    code, summary = _main(capsys, out, "--pages", "2-2", "--restore")
    assert code == 1
    assert "after its candidate was accepted" in summary["refused"][0]["reason"]


def test_a_page_accepted_twice_goes_back_step_by_step(
    out: Path, models: Models, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(out)
    steps = [rows]
    for version in ("new", "newest"):
        models.version = version
        _redo(out, "page", "3-3")
        assert _main(capsys, out, "--pages", "3-3", "--accept")[0] == 0
        steps.append(_rows(out))

    for expected in (steps[1], steps[0]):
        assert _main(capsys, out, "--pages", "3-3", "--restore")[0] == 0
        now = _rows(out)
        assert now["units"] == expected["units"]
        assert now["summaries"] == expected["summaries"]
        assert now["citations"] == expected["citations"]
    assert _main(capsys, out, "--pages", "3-3", "--restore")[0] == 1


def test_a_failed_page_gets_no_candidate_and_the_others_do(
    out: Path, models: Models
) -> None:
    models.fail = {2}
    rows, files = _rows(out), _files(out)

    result = _redo(out, "page", "2,3")

    assert (result.exit_code, result.items[0].candidates) == (1, (3,))
    after = _rows(out)
    assert _changed(rows, after, "units") == []
    assert _files(out) == files


def test_a_stopped_redo_keeps_its_candidates_and_a_rerun_makes_the_rest(
    out: Path, models: Models
) -> None:
    models.stop_at = 3

    result = _redo(out, "summary", "2,3,4", concurrency=1)

    assert (result.exit_code, result.items[0].candidates) == (3, (2,))
    assert result.items[0].units_left == 2
    models.stop_at = None
    assert _redo(out, "summary", "2,3,4").items[0].candidates == (3, 4)


def test_a_dry_run_changes_nothing_and_a_kept_edit_needs_force(
    out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _redo(out, "summary", "2-2")
    database = hashlib.sha256((out / DATABASE_NAME).read_bytes()).hexdigest()
    code, summary = _main(capsys, out, "--pages", "2-2", "--accept", "--dry-run")
    assert (code, [item["page"] for item in summary["candidates"]]) == (0, [2])
    assert hashlib.sha256((out / DATABASE_NAME).read_bytes()).hexdigest() == database

    edited = out / "doc_summary.md"
    edited.write_text("edited by hand\n", encoding="utf-8")
    code, summary = _main(capsys, out, "--pages", "1-", "--accept")
    assert (code, summary["kept"]) == (0, [str(edited)])
    assert edited.read_text(encoding="utf-8") == "edited by hand\n"
    code, summary = _main(capsys, out, "--pages", "1-", "--restore", "--force")
    assert code == 0
    assert str(edited) in summary["written"]


def test_only_a_redo_adds_the_table_and_other_commands_work_beside_it(
    out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def tables() -> set[str]:
        connection = sqlite3.connect(out / DATABASE_NAME)
        try:
            return {
                name for (name,) in connection.execute("SELECT name FROM sqlite_master")
            }
        finally:
            connection.close()

    assert "page_candidates" not in tables()
    code, summary = _main(capsys, out)
    assert (code, summary["candidates"]) == (0, [])
    assert "page_candidates" not in tables()
    _redo(out, "summary", "2-2")
    assert "page_candidates" in tables()

    async def reopen() -> None:
        async with open_store(out) as store:
            assert len(store.documents()) == 2

    asyncio.run(reopen())
    drop = ["drop", "--input", str(out), "--files", "doc.pdf", "--json"]
    assert entry.main(drop) == 0
    with sqlite3.connect(out / DATABASE_NAME) as connection:
        count = connection.execute("SELECT count(*) FROM page_candidates").fetchone()
    connection.close()
    assert count == (0,)


def test_a_document_without_stored_pages_is_refused(
    out: Path, make_pdf: MakePdf
) -> None:
    make_pdf("in/unknown.pdf", num_pages=2)
    spec = make_spec(
        out.parent / "in" / "unknown.pdf", output=out, redo="summary", pages="1,2"
    )
    planned = core.plan(spec, make_settings())
    assert [item.reason for item in planned.refused] == [
        "'unknown' has no stored pages to redo."
    ]


def test_a_page_is_read_under_the_stored_image_values_with_a_warning_otherwise(
    out: Path,
) -> None:
    assert _plan(out, "page", "2-2").warnings == ()
    connection = sqlite3.connect(out / DATABASE_NAME)
    ((record,),) = connection.execute(
        "SELECT image_settings FROM documents WHERE name = 'doc'"
    )
    stored = {**json.loads(record), "jpeg_quality": 61, "render_strategy": "earlier"}
    with connection:
        connection.execute(
            "UPDATE documents SET image_settings = ? WHERE name = 'doc'",
            (json.dumps(stored),),
        )
    connection.close()

    planned = _plan(out, "page", "2-2")

    (item,) = planned.to_process
    assert item.images is not None
    assert item.images.jpeg_quality == 61
    (warning,) = planned.warnings
    assert "other image settings" in warning
    assert "render_strategy" in warning
    assert "jpeg_quality" not in warning
    (item,) = _plan(out, "page", "2-2", jpeg_quality=80).to_process
    assert item.images is not None
    assert item.images.jpeg_quality == 80
    assert _plan(out, "summary", "2-2").warnings == ()
