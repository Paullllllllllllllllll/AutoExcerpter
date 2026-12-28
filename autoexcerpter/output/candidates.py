"""Page candidates: new versions of stored pages, kept beside the stored ones.

``run --redo`` writes one candidate per page: a new summary (kind
``summary``), or a new transcription with its summary (kind ``page``). The
stored page stays valid until its candidate is accepted
(:mod:`autoexcerpter.review`).

The table is a schema component of its own. It is created the first time a
redo or a decision opens the database for writing. A store without it stays
as it is, and a version of the tool that does not know the component still
works on a store that has it, ``drop`` included.

A row of ``page_candidates`` holds two snapshots as JSON: ``stored`` is the
page as it was when the candidate was made, ``candidate`` the rows that
replace it. A snapshot maps ``transcription`` and ``summary`` to the columns
of the page's ``units`` rows and ``bullets`` to those of its ``summaries``
row; a candidate of kind ``summary`` has no ``transcription``. Accepting
writes ``candidate`` over the page, and only while the page still equals
``stored``; restoring does the reverse. ``citations`` keeps the rows of the
citation index that the acceptance changed, as they were before.

``status`` is ``open``, ``accepted``, ``rejected`` or ``restored`` (accepted
once, then replaced by the old page). A page has at most one open candidate.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from autoexcerpter.common.sqlite import read
from autoexcerpter.common.store import (
    Component,
    Lease,
    Store,
    UnitResult,
    bounded_error,
    check_schema,
    refresh_documents,
)
from autoexcerpter.output.store import COMPONENT as TOOL_COMPONENT
from autoexcerpter.output.store import (
    KIND_SUMMARY,
    KIND_TRANSCRIPTION,
    FolderState,
    SummaryRow,
    changed_schema,
    database_path,
    read_pages,
)
from autoexcerpter.rendering.citations import Citation
from autoexcerpter.rendering.page_numbering import PageNumberProcessor
from autoexcerpter.rendering.summary import build_render_context

__all__ = [
    "BULLETS",
    "COMPONENT",
    "REDO_KINDS",
    "REDO_PAGE",
    "REDO_SUMMARY",
    "Candidate",
    "CandidateDraft",
    "CitationChange",
    "IndexRow",
    "RedoPages",
    "Snapshot",
    "current_page",
    "finish_changes",
    "mark_decided",
    "open_pages",
    "read_candidates",
    "redo_pages",
    "replace_pages",
    "write_candidate",
]

REDO_SUMMARY: Final = "summary"
REDO_PAGE: Final = "page"
REDO_KINDS: Final = (REDO_SUMMARY, REDO_PAGE)

BULLETS: Final = "bullets"
"""The part of a snapshot that holds the page's ``summaries`` row."""

_V1 = """
CREATE TABLE page_candidates (
    candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents (doc_id),
    idx INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('summary', 'page')),
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'accepted', 'rejected', 'restored')),
    input_sha256 TEXT NOT NULL,
    image_settings TEXT,
    stored TEXT NOT NULL,
    candidate TEXT NOT NULL,
    citations TEXT,
    run_id TEXT NOT NULL REFERENCES runs (run_id),
    created_at TEXT NOT NULL,
    decided_run_id TEXT REFERENCES runs (run_id),
    decided_at TEXT
);
CREATE UNIQUE INDEX page_candidates_open ON page_candidates (doc_id, idx)
    WHERE status = 'open';
CREATE INDEX page_candidates_by_page ON page_candidates (doc_id, idx);
"""

COMPONENT: Final = Component("page_candidates", (_V1,))
"""The candidates' schema component; only redo runs and decisions register it."""

type Snapshot = dict[str, dict[str, Any] | None]
"""A page's stored rows: the columns of each part, None for a missing row."""


@dataclass(frozen=True)
class IndexRow:
    """A ``citations`` row with its column values as stored."""

    text: str
    pages: str | None
    partial: int
    doi: str | None = None
    url: str | None = None
    metadata: str | None = None


@dataclass(frozen=True)
class Candidate:
    """A ``page_candidates`` row; *idx* is the page's 0-based position."""

    candidate_id: int
    doc_id: int
    idx: int
    kind: str
    status: str
    input_sha256: str
    stored: Snapshot
    candidate: Snapshot
    citations: tuple[IndexRow, ...]
    run_id: str
    created_at: str

    @property
    def replacement(self) -> Snapshot:
        """The whole page as it is once the candidate is accepted."""
        return {**self.stored, **self.candidate}


@dataclass(frozen=True)
class CandidateDraft:
    """A new candidate as a redo run made it.

    *transcription* is None for a new summary alone. *image_settings* is the
    record of the settings the page was read with.
    """

    kind: str
    input_sha256: str
    summary: UnitResult
    row: SummaryRow
    transcription: UnitResult | None = None
    image_settings: Mapping[str, Any] | None = None


def _json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=str)


def _now(store: Store) -> str:
    moment = datetime.fromtimestamp(store.clock(), tz=UTC)
    return moment.isoformat(timespec="milliseconds")


# =============================================================================
# Snapshots
# =============================================================================


def _row(
    connection: sqlite3.Connection, table: str, key: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Return the row of *table* with *key*, the key columns left out."""
    where = " AND ".join(f"{name} = ?" for name in key)
    cursor = connection.execute(
        f"SELECT * FROM {table} WHERE {where}", tuple(key.values())
    )
    values = cursor.fetchone()
    if values is None:
        return None
    names = [column[0] for column in cursor.description]
    return {
        name: value
        for name, value in zip(names, values, strict=True)
        if name not in key
    }


def current_page(connection: sqlite3.Connection, doc_id: int, idx: int) -> Snapshot:
    """Return the stored page *idx* as a snapshot, column values unchanged."""
    page = {"doc_id": doc_id, "idx": idx}
    return {
        KIND_TRANSCRIPTION: _row(
            connection, "units", {**page, "kind": KIND_TRANSCRIPTION}
        ),
        KIND_SUMMARY: _row(connection, "units", {**page, "kind": KIND_SUMMARY}),
        BULLETS: _row(connection, "summaries", page),
    }


def _unit_columns(
    result: UnitResult, stored: Mapping[str, Any] | None, store: Store
) -> dict[str, Any]:
    """Return the ``units`` columns of *result* as the store would write them.

    They carry the run that made the result, not the one that accepts it: a
    unit's run names the schema its request was sent with.
    """
    known = stored or {}
    source, label = result.source_index, result.label
    return {
        "status": result.status,
        "outcome": result.outcome,
        "source_index": known.get("source_index") if source is None else source,
        "label": known.get("label") if label is None else label,
        "content": result.content,
        "tool": store.tool,
        "model": result.model,
        "provider": result.provider,
        "run_id": store.run_id,
        "attempts": 1 if result.attempts is None else result.attempts,
        "usage": _json(result.usage),
        "error": bounded_error(result.error),
        "error_type": result.error_type,
        "provenance": _json(result.provenance),
        "response_id": result.response_id,
        "stale": 0,
        "updated_at": _now(store),
    }


async def write_candidate(store: Store, lease: Lease, draft: CandidateDraft) -> None:
    """Add *draft* as the open candidate of its page, beside the stored page.

    The snapshot of the stored page is taken in the same transaction.

    Raises:
        LeaseLostError: The lease expired or passed to another holder.
        sqlite3.IntegrityError: The page already has an open candidate.
    """
    if store.run_id is None:
        raise RuntimeError("write_candidate needs a begun run")
    doc_id, idx, row = lease.doc_id, draft.summary.idx, draft.row

    def insert(connection: sqlite3.Connection) -> None:
        stored = current_page(connection, doc_id, idx)
        candidate: Snapshot = {}
        if draft.transcription is not None:
            candidate[KIND_TRANSCRIPTION] = _unit_columns(
                draft.transcription, stored[KIND_TRANSCRIPTION], store
            )
        candidate[KIND_SUMMARY] = _unit_columns(
            draft.summary, stored[KIND_SUMMARY], store
        )
        candidate[BULLETS] = {
            "page": row.page,
            "page_information": _json(row.page_information),
            "bullet_points": _json(row.bullet_points),
            "page_references": _json(row.references),
        }
        connection.execute(
            "INSERT INTO page_candidates (doc_id, idx, kind, input_sha256, "
            "image_settings, stored, candidate, run_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                doc_id,
                idx,
                draft.kind,
                draft.input_sha256,
                _json(draft.image_settings),
                _json(stored),
                _json(candidate),
                store.run_id,
                _now(store),
            ),
        )

    await store.write(lease, insert)


# =============================================================================
# Reads
# =============================================================================


def _has_table(path: Path) -> bool:
    state = check_schema(path, (TOOL_COMPONENT, COMPONENT))
    return "page_candidates" in state.tables


def read_candidates(
    root: Path, doc_id: int, idxs: Collection[int] | None = None
) -> list[Candidate]:
    """Return the candidates of a document in page order, the oldest first.

    *idxs* keeps those of some pages. A store without the table has none.
    """
    path = database_path(root)
    if not _has_table(path):
        return []

    def query(connection: sqlite3.Connection) -> list[Candidate]:
        rows = connection.execute(
            "SELECT candidate_id, doc_id, idx, kind, status, input_sha256, stored, "
            "candidate, citations, run_id, created_at FROM page_candidates "
            "WHERE doc_id = ? ORDER BY idx, candidate_id",
            (doc_id,),
        )
        return [
            Candidate(
                candidate_id=int(row[0]),
                doc_id=int(row[1]),
                idx=int(row[2]),
                kind=str(row[3]),
                status=str(row[4]),
                input_sha256=str(row[5]),
                stored=json.loads(row[6]),
                candidate=json.loads(row[7]),
                citations=tuple(
                    IndexRow(**entry) for entry in json.loads(row[8] or "[]")
                ),
                run_id=str(row[9]),
                created_at=str(row[10]),
            )
            for row in rows
            if idxs is None or int(row[2]) in idxs
        ]

    return read(path, query)


def open_pages(root: Path, doc_id: int) -> frozenset[int]:
    """Return the pages of a document that have an open candidate."""
    path = database_path(root)
    if not _has_table(path):
        return frozenset()

    def query(connection: sqlite3.Connection) -> frozenset[int]:
        rows = connection.execute(
            "SELECT idx FROM page_candidates WHERE doc_id = ? AND status = 'open'",
            (doc_id,),
        )
        return frozenset(int(idx) for (idx,) in rows)

    return read(path, query)


@dataclass(frozen=True)
class RedoPages:
    """The pages a redo run works in one document.

    *pages* get a new candidate, *held* have an open one and are left alone.
    *refusal* says why the document is not worked at all.
    """

    pages: tuple[int, ...] = ()
    held: tuple[int, ...] = ()
    refusal: str | None = None


def redo_pages(
    folder: FolderState,
    name: str,
    root: Path,
    *,
    kind: str,
    selected: Iterable[int],
    input_sha256: str | None,
    schemas: Mapping[str, str | None],
) -> RedoPages:
    """Return which *selected* pages of document *name* a redo run works.

    The document is refused when the input is not the one its pages were made
    from, when a selected page lacks the stored result the redo starts from,
    or when the run's *schemas* would mix with those of the pages that stay.
    """
    doc_id = folder.doc_id(name)
    units = folder.units(name)
    if doc_id is None or not units:
        return RedoPages(refusal=f"'{name}' has no stored pages to redo.")
    if input_sha256 is None or folder.input_sha256(name) != input_sha256:
        return RedoPages(
            refusal=(
                f"The input of '{name}' is not the file its stored pages were made "
                "from: its SHA-256 differs or is unknown."
            )
        )
    pages = tuple(selected)
    if not pages:
        return RedoPages(refusal=f"--pages names no stored page of '{name}'.")
    needs = {
        KIND_TRANSCRIPTION: ("done",) if kind == REDO_SUMMARY else ("done", "failed"),
        KIND_SUMMARY: ("done", "failed"),
    }
    for part, statuses in needs.items():
        states = units.get(part, {})
        lacking = [i for i in pages if states.get(i, ("pending", 0))[0] not in statuses]
        if lacking:
            listed = ", ".join(str(idx + 1) for idx in lacking)
            return RedoPages(
                refusal=(
                    f"'{name}' has no stored {part} for page(s) {listed}; a run "
                    "without --redo makes what is missing."
                )
            )
    writes = {
        KIND_TRANSCRIPTION: pages if kind == REDO_PAGE else (),
        KIND_SUMMARY: pages,
    }
    mixed = changed_schema(
        units, folder.schemas(name), schemas, writes, independent=True
    )
    if mixed is not None:
        return RedoPages(
            refusal=(
                f"The {mixed} schema changed for '{name}' since its other pages were "
                "made. Pass the earlier schema with --schemas-dir; the database "
                "keeps its text in its artifacts."
            )
        )
    held = open_pages(root, doc_id)
    return RedoPages(
        pages=tuple(i for i in pages if i not in held),
        held=tuple(i for i in pages if i in held),
    )


# =============================================================================
# Decisions
# =============================================================================


def _change_page(
    connection: sqlite3.Connection, doc_id: int, idx: int, page: Snapshot
) -> None:
    """Write the parts of *page* over the stored page *idx*.

    A part *page* lacks stays as it is. The transcription goes first, since
    its change marks the summary stale.
    """
    for kind in (KIND_TRANSCRIPTION, KIND_SUMMARY):
        columns = page.get(kind)
        if columns is not None:
            connection.execute(
                f"UPDATE units SET {', '.join(f'{name} = ?' for name in columns)} "
                "WHERE doc_id = ? AND kind = ? AND idx = ?",
                (*columns.values(), doc_id, kind, idx),
            )
    if BULLETS not in page:
        return
    connection.execute(
        "DELETE FROM summaries WHERE doc_id = ? AND idx = ?", (doc_id, idx)
    )
    row = page[BULLETS]
    if row is not None:
        connection.execute(
            f"INSERT INTO summaries (doc_id, idx, {', '.join(row)}) "
            f"VALUES (?, ?{', ?' * len(row)})",
            (doc_id, idx, *row.values()),
        )


def finish_changes(connection: sqlite3.Connection, store: Store, doc_id: int) -> None:
    """Stamp the document as changed by the run and its files as stale."""
    refresh_documents(connection, doc_id)
    connection.execute(
        "UPDATE documents SET last_run_id = ?, updated_at = ? WHERE doc_id = ?",
        (store.run_id, _now(store), doc_id),
    )
    connection.execute("UPDATE outputs SET stale = 1 WHERE doc_id = ?", (doc_id,))


def mark_decided(
    connection: sqlite3.Connection,
    store: Store,
    candidate: Candidate,
    status: str,
    citations: Sequence[IndexRow] | None = None,
) -> None:
    """Record the decision on *candidate*; None keeps its citation rows."""
    kept = None if citations is None else _json([asdict(row) for row in citations])
    connection.execute(
        "UPDATE page_candidates SET status = ?, decided_run_id = ?, decided_at = ?, "
        "citations = COALESCE(?, citations) WHERE candidate_id = ?",
        (status, store.run_id, _now(store), kept, candidate.candidate_id),
    )


# =============================================================================
# Citation index
# =============================================================================


@dataclass(frozen=True)
class CitationChange:
    """What replacing pages did to the citation index.

    *previous* are the changed and removed rows as they were. *unsettled*
    counts the citations of the replaced pages whose stored row was left as
    it is, because it does not match the old summaries: a row merged with
    another by a shared DOI, or an index of another version.
    """

    previous: tuple[IndexRow, ...] = ()
    unsettled: int = 0


def replace_pages(
    connection: sqlite3.Connection,
    doc_id: int,
    pages: Mapping[int, Snapshot],
    known: Sequence[IndexRow] | None = None,
) -> CitationChange:
    """Write *pages* over the stored ones and carry them into the citation index.

    Only the index rows whose citation or page list differs between the old
    and the new summaries change; every other row keeps its values and only
    its position may move. A new row takes its OpenAlex metadata from the row
    it replaces or from *known*, else it has none, since no lookup is made.
    On acceptance, an empty index despite existing citations stays empty.
    On restoration, *known* records which rows the acceptance displaced.
    """
    before = _consolidated(connection, doc_id)
    for idx, page in pages.items():
        _change_page(connection, doc_id, idx, page)
    after = _consolidated(connection, doc_id)
    rows = [
        IndexRow(*row)
        for row in connection.execute(
            "SELECT text, pages, partial, doi, url, metadata FROM citations "
            "WHERE doc_id = ? ORDER BY position",
            (doc_id,),
        )
    ]
    if before == after or (before and not rows and not known):
        return CitationChange()
    change, new = _merge(rows, before, after, known)
    if new != rows:
        connection.execute("DELETE FROM citations WHERE doc_id = ?", (doc_id,))
        connection.executemany(
            "INSERT INTO citations (doc_id, position, text, pages, partial, doi, "
            "url, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (doc_id, position, *asdict(row).values())
                for position, row in enumerate(new, start=1)
            ],
        )
    return change


def _consolidated(connection: sqlite3.Connection, doc_id: int) -> dict[str, IndexRow]:
    """Return the citations of the stored summaries by text, without metadata."""
    (kind,) = connection.execute(
        "SELECT kind FROM documents WHERE doc_id = ?", (doc_id,)
    ).fetchone()
    _, summaries = read_pages(connection, doc_id)
    manager, _ = build_render_context(
        PageNumberProcessor().adjust_and_sort_page_numbers(summaries),
        position_label="pdf" if kind == "pdf" else "image",
        openalex_enabled=False,
    )
    return {
        citation.raw_text: IndexRow(citation.raw_text, pages, int(citation.partial))
        for citation, pages in manager.get_citations_with_pages()
    }


def _merge(
    rows: Sequence[IndexRow],
    before: Mapping[str, IndexRow],
    after: Mapping[str, IndexRow],
    known: Sequence[IndexRow] | None,
) -> tuple[CitationChange, list[IndexRow]]:
    """Return the index *rows* with the difference of *before* and *after* applied."""
    index = {row.text: row for row in rows}
    removed = None if known is None else {row.text for row in known}
    replaced: dict[str, IndexRow | None] = {}
    added: list[str] = []
    unsettled = 0
    for text in dict.fromkeys((*before, *after)):
        old, new, held = before.get(text), after.get(text), index.get(text)
        if old == new:
            continue
        if old is None and held is None:
            # Restoration can only bring back rows the acceptance removed.
            if removed is None or text in removed:
                added.append(text)
        elif (
            old is None
            or held is None
            or (held.pages, held.partial) != (old.pages, old.partial)
        ):
            unsettled += 1
        else:
            replaced[text] = new
    previous = tuple(index[text] for text in replaced)
    merged: list[IndexRow] = []
    for row in rows:
        new = replaced.get(row.text, row)
        if new is not None:
            merged.append(row if new is row else _with_metadata(new, (row,)))
    order = list(after)
    sources = tuple(known or ()) + previous
    for text in added:
        places = {row.text: place for place, row in enumerate(merged, start=1)}
        preceding = reversed(order[: order.index(text)])
        place = next((places[name] for name in preceding if name in places), 0)
        merged.insert(place, _with_metadata(after[text], sources))
    return CitationChange(previous, unsettled), merged


def _with_metadata(row: IndexRow, sources: Sequence[IndexRow]) -> IndexRow:
    """Return *row* with the metadata of the source that is the same citation."""
    match = next((source for source in sources if source.text == row.text), None)
    if match is None:
        key = Citation(raw_text=row.text).normalized_key
        match = next(
            (s for s in sources if Citation(raw_text=s.text).normalized_key == key),
            None,
        )
    if match is None:
        return row
    return replace(row, doi=match.doi, url=match.url, metadata=match.metadata)
