"""AutoExcerpter's store: its schema component, read views, writes and resume.

Every output folder holds one ``autoexcerpter.sqlite``. Its core tables come
from :mod:`autoexcerpter.common.store`; this module adds the tool's
component: the content tables ``summaries`` and ``citations``, a trigger and
the views below.

A document is one input item, named by its output stem (``doc`` for
``doc.pdf``, the folder name for an image folder), of kind ``pdf`` or
``images``. Each page has two units with the same ``idx``, the page's
position in the item (``original_input_order_index``):

- ``transcription``: ``label`` is the page image name and ``source_index``
  the 0-based PDF page index or the image file name; ``content`` holds the
  cleaned text, or the placeholder text of a failed page; ``outcome`` is
  ``ok``, ``blank`` or ``failed``; ``provenance`` holds the image provenance
  and the source file.
- ``summary``: same ``label`` and ``source_index``; ``content`` stays NULL,
  the summary itself is a ``summaries`` row. ``outcome`` is ``ok``,
  ``blank`` (the placeholder of a blank page), ``placeholder`` (the
  placeholder of a page whose transcription failed) or ``failed`` (the
  summary call failed; its row holds the error placeholder). A change of
  the page's transcription unit (its status or content) marks a summary
  that is not pending stale, so resume summarizes the page again.

``summaries`` holds one row per summarized page (``page`` is its 1-based
position, ``page_information``, ``bullet_points`` and ``page_references``
are JSON); ``citations`` the document's consolidated citations in index
order. Units carry the model and provider of their role. ``batch_jobs``
holds one row per document with batch work in flight: the
``run --batch`` whose stored spec governs its later steps and the summary
context it used (see :mod:`autoexcerpter.batch`).

Read contract
=============

Outside code reads the store only through these views; the tables behind
them may change between versions, the views stay stable.

``page_text``
    One transcription row per page, ordered by document and
    ``order_index``: ``document``, ``kind`` (``transcription``),
    ``page_index`` (the 0-based PDF page, NULL for an image),
    ``image_name``, ``order_index``, ``text``, ``status`` (pending, done or
    failed), ``model``, ``usage`` (JSON token counts), ``outcome`` (ok,
    blank or failed), ``error``, ``provider`` and ``run_id``. These are the
    columns of ChronoTranscriber's ``page_text``.

``page_summaries``
    One summary row per page, ordered by document and ``order_index``:
    ``document``, ``order_index``, ``page``, ``image_name``, ``status``,
    ``stale`` (1 when the page's transcription changed since), ``outcome``,
    ``page_information``, ``bullet_points``, ``page_references`` (JSON),
    ``model``, ``usage``, ``error``, ``provider`` and ``run_id``.

``document_citations``
    The consolidated citations, ordered by document and ``position``:
    ``document``, ``position``, ``text``, ``pages``, ``partial``, ``doi``,
    ``url`` and ``metadata`` (JSON, from OpenAlex).

``document_status``
    One row per document: ``document``, ``kind`` (pdf or images),
    ``input_path``, ``status`` (pending, partial, complete or failed),
    ``units_total``, ``units_done``, ``units_failed``, ``units_pending``,
    ``last_run_id`` and ``updated_at``.

``page_attempts``
    One row per provider attempt in the order they were made: ``document``,
    ``kind``, ``order_index``, ``response_id``, ``run_id``, ``provider``,
    ``model``, ``attempt``, ``submission_id``, ``custom_id``, ``raw`` (the
    response body as received), ``raw_kind``, ``usage``, ``error``,
    ``http_status``, ``created_at`` and ``role`` (orientation, transcription, summary
    or verification).

Open the database read-only and close it after the query, so that a running
item never waits on the reader::

    import sqlite3
    from pathlib import Path

    database = Path("out") / "autoexcerpter.sqlite"
    connection = sqlite3.connect(
        f"{database.resolve().as_uri()}?mode=ro", uri=True
    )
    try:
        rows = connection.execute(
            "SELECT order_index, image_name, status, text FROM page_text "
            "WHERE document = ? ORDER BY order_index",
            ("doc",),
        ).fetchall()
    finally:
        connection.close()
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import os
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib import metadata
from pathlib import Path
from typing import Any, Final

from autoexcerpter.common.native import MODEL_DERIVED_IMAGE_KEYS, changed_image_settings
from autoexcerpter.common.selection import PageRange
from autoexcerpter.common.sqlite import read, read_only
from autoexcerpter.common.store import (
    BLOCKING_SUBMISSIONS,
    Component,
    Lease,
    PlannedUnit,
    ResumeState,
    SchemaState,
    Store,
    StoreError,
    UnitKey,
    UnitResult,
    UnitRow,
    VersionlessDatabaseError,
    WriterOptions,
    check_schema,
)
from autoexcerpter.constants import is_blank_transcription

__all__ = [
    "COMPONENT",
    "DATABASE_NAME",
    "KIND_SUMMARY",
    "KIND_TRANSCRIPTION",
    "MODEL_NOTE_PREFIX",
    "SCHEMA_SHA256_KEYS",
    "TOOL",
    "UNIT_KINDS",
    "UNKNOWN_SCHEMA_OUTCOMES",
    "VIEWS",
    "BatchJob",
    "CitationRow",
    "Classification",
    "FolderState",
    "InputMismatchError",
    "ItemState",
    "NotAStoreError",
    "ResumeRequest",
    "SummaryRow",
    "begin_run",
    "changed_schema",
    "classify",
    "database_path",
    "delete_batch_job",
    "document_kind",
    "drop_batch_job",
    "image_changes",
    "image_settings_record",
    "lease_reason",
    "model_derived_keys",
    "open_store",
    "plan_pages",
    "read_batch_jobs",
    "read_citations",
    "read_folder",
    "read_only_connection",
    "read_pages",
    "read_store",
    "run_writes",
    "schema_record",
    "schema_refusal",
    "settings_fingerprint",
    "store_artifacts",
    "tool_version",
    "transcription_outcome",
    "unit_schemas",
    "unit_states",
    "write_batch_job",
    "write_citations",
    "write_summary",
]

TOOL: Final = "autoexcerpter"
DATABASE_NAME: Final = "autoexcerpter.sqlite"

KIND_TRANSCRIPTION: Final = "transcription"
KIND_SUMMARY: Final = "summary"
UNIT_KINDS: Final = (KIND_TRANSCRIPTION, KIND_SUMMARY)

VIEWS: Final = (
    "page_text",
    "page_summaries",
    "document_citations",
    "document_status",
    "page_attempts",
)

_SCHEMA = """
CREATE TABLE summaries (
    doc_id INTEGER NOT NULL REFERENCES documents (doc_id),
    idx INTEGER NOT NULL,
    page INTEGER,
    page_information TEXT,
    bullet_points TEXT,
    page_references TEXT,
    PRIMARY KEY (doc_id, idx)
);
CREATE TABLE citations (
    doc_id INTEGER NOT NULL REFERENCES documents (doc_id),
    position INTEGER NOT NULL CHECK (position >= 1),
    text TEXT NOT NULL,
    pages TEXT,
    partial INTEGER NOT NULL DEFAULT 0 CHECK (partial IN (0, 1)),
    doi TEXT,
    url TEXT,
    metadata TEXT,
    PRIMARY KEY (doc_id, position)
);
CREATE TRIGGER summaries_stale_on_transcription
AFTER UPDATE OF status, content ON units
WHEN NEW.kind = 'transcription'
AND (OLD.status IS NOT NEW.status OR OLD.content IS NOT NEW.content)
BEGIN
    UPDATE units SET stale = 1
    WHERE doc_id = NEW.doc_id AND kind = 'summary' AND idx = NEW.idx
    AND status != 'pending';
END;
CREATE VIEW page_text AS
SELECT
    d.name AS document,
    u.kind AS kind,
    CASE WHEN typeof(u.source_index) = 'integer'
        THEN u.source_index END AS page_index,
    u.label AS image_name,
    u.idx AS order_index,
    u.content AS text,
    u.status AS status,
    u.model AS model,
    u.usage AS usage,
    u.outcome AS outcome,
    u.error AS error,
    u.provider AS provider,
    u.run_id AS run_id
FROM units AS u
JOIN documents AS d ON d.doc_id = u.doc_id
WHERE u.kind = 'transcription'
ORDER BY d.name, u.idx;
CREATE VIEW page_summaries AS
SELECT
    d.name AS document,
    u.idx AS order_index,
    s.page AS page,
    u.label AS image_name,
    u.status AS status,
    u.stale AS stale,
    u.outcome AS outcome,
    s.page_information AS page_information,
    s.bullet_points AS bullet_points,
    s.page_references AS page_references,
    u.model AS model,
    u.usage AS usage,
    u.error AS error,
    u.provider AS provider,
    u.run_id AS run_id
FROM units AS u
JOIN documents AS d ON d.doc_id = u.doc_id
LEFT JOIN summaries AS s ON s.doc_id = u.doc_id AND s.idx = u.idx
WHERE u.kind = 'summary'
ORDER BY d.name, u.idx;
CREATE VIEW document_citations AS
SELECT
    d.name AS document,
    c.position AS position,
    c.text AS text,
    c.pages AS pages,
    c.partial AS partial,
    c.doi AS doi,
    c.url AS url,
    c.metadata AS metadata
FROM citations AS c
JOIN documents AS d ON d.doc_id = c.doc_id
ORDER BY d.name, c.position;
CREATE VIEW document_status AS
SELECT
    name AS document,
    kind,
    input_path,
    status,
    units_total,
    units_done,
    units_failed,
    units_pending,
    last_run_id,
    updated_at
FROM documents
ORDER BY name;
CREATE VIEW page_attempts AS
SELECT
    d.name AS document,
    r.kind AS kind,
    r.idx AS order_index,
    r.response_id AS response_id,
    r.run_id AS run_id,
    r.provider AS provider,
    r.model AS model,
    r.attempt AS attempt,
    r.submission_id AS submission_id,
    r.custom_id AS custom_id,
    r.raw AS raw,
    r.raw_kind AS raw_kind,
    r.usage AS usage,
    r.error AS error,
    r.http_status AS http_status,
    r.created_at AS created_at,
    r.role AS role
FROM responses AS r
LEFT JOIN documents AS d ON d.doc_id = r.doc_id
ORDER BY r.response_id;
CREATE TABLE batch_jobs (
    doc_id INTEGER PRIMARY KEY REFERENCES documents (doc_id),
    run_id TEXT NOT NULL REFERENCES runs (run_id),
    context TEXT
);
"""

COMPONENT: Final = Component(TOOL, (_SCHEMA, ""))
"""The tool's schema component at version 2: its first step creates the
content tables, the views and the batch jobs; the empty second step carries
the version number. A database below version 2 is refused (see
:class:`NotAStoreError`)."""

_COMPONENTS: Final = (COMPONENT,)


class NotAStoreError(StoreError):
    """Signal a database without the tool's schema version.

    The database is versionless, or carries no ``autoexcerpter`` component of
    :data:`COMPONENT`'s version.
    """


# Spec fields that do not shape the outputs' content.
_UNFINGERPRINTED_PREFIXES: Final = ("input.", "run.")
_UNFINGERPRINTED: Final = frozenset({"output.directory", "output.formats"})

MODEL_NOTE_PREFIX: Final = "Resume with another model:"
"""The start of the note a resume with another model records."""


def tool_version() -> str:
    """Return the installed version of the tool, or ``unknown``."""
    try:
        return metadata.version(TOOL)
    except metadata.PackageNotFoundError:
        return "unknown"


def database_path(root: Path) -> Path:
    """Return the database file of output folder *root*."""
    return Path(root) / DATABASE_NAME


def open_store(
    root: Path,
    *,
    clock: Callable[[], float] = time.time,
    writer: WriterOptions | None = None,
    extra: Sequence[Component] = (),
) -> Store:
    """Return the store of output folder *root*, not yet opened.

    ``async with open_store(root) as store`` opens its writer, creating the
    database when missing. A database the store refuses raises its
    :class:`~autoexcerpter.common.store.StoreError` here. *extra* names further
    schema components, whose tables the opening creates when missing.
    """
    _schema(root)
    return Store(
        database_path(root),
        TOOL,
        tool_version=tool_version(),
        components=(*_COMPONENTS, *extra),
        clock=clock,
        writer=writer,
    )


def _schema(root: Path) -> SchemaState:
    """Return the schema state of *root*'s database; refuse one not current.

    A versionless database, and one below :data:`COMPONENT`'s version, raise
    :class:`NotAStoreError`; a newer or unreadable one the store's error.
    """
    path = database_path(root)
    try:
        state = check_schema(path, _COMPONENTS)
    except VersionlessDatabaseError as exc:
        raise NotAStoreError(_not_a_store(path)) from exc
    if not state.empty and state.versions.get(TOOL, 0) < COMPONENT.version:
        raise NotAStoreError(_not_a_store(path))
    return state


def _not_a_store(path: Path) -> str:
    return (
        f"{path} is not an AutoExcerpter store: it carries no {TOOL!r} schema "
        f"version {COMPONENT.version}. It is left as it is."
    )


def read_store(root: Path) -> Store | None:
    """Return the store of *root* for reads only; None without a database.

    The store is not opened: its read methods use short read-only
    connections. A database that is not a current store, newer or
    unreadable raises the
    :class:`~autoexcerpter.common.store.StoreError` that refuses it.
    """
    state = _schema(root)
    if not state.exists or state.empty:
        return None
    return Store(state.path, TOOL, components=_COMPONENTS)


@contextlib.contextmanager
def read_only_connection(root: Path) -> Iterator[sqlite3.Connection]:
    """Yield a ``mode=ro`` connection to *root*'s database; close it after.

    The schema is checked first, as for :func:`read_store`;
    ``FileNotFoundError`` without a database.
    """
    state = _schema(root)
    if not state.exists:
        raise FileNotFoundError(f"No database at {state.path}")
    with read_only(state.path) as connection:
        yield connection


def document_kind(item_kind: str) -> str:
    """Return the document kind of an item kind: ``pdf`` or ``images``."""
    return "pdf" if item_kind == "pdf" else "images"


def _plain(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return *value* as JSON would store it (tuples become lists)."""
    plain = json.loads(json.dumps(dict(value), ensure_ascii=False, default=str))
    return plain if isinstance(plain, dict) else {}


def image_settings_record(
    settings: Mapping[str, Any], model_type: str | None = None
) -> dict[str, Any]:
    """Return the image-settings record a document's pages are produced with.

    *settings* is the resolved image config of the run's model, *model_type*
    its model family (kept from *settings* when None). The record holds the
    values the image-settings fingerprint covers, in their stored JSON form.
    """
    record = dict(settings)
    if model_type is not None:
        record["model_type"] = model_type
    return _plain(record)


def model_derived_keys(
    recorded: Mapping[str, Any], current: Mapping[str, Any]
) -> frozenset[str]:
    """Return the keys of an image config computed from the model.

    In the OpenAI section ``llm_detail`` is overwritten with the detail the
    model resolves, so it is model-derived when both configs are OpenAI's.
    """
    if recorded.get("model_type") == current.get("model_type") == "openai":
        return MODEL_DERIVED_IMAGE_KEYS | {"llm_detail"}
    return MODEL_DERIVED_IMAGE_KEYS


# =============================================================================
# Run stamps
# =============================================================================


def settings_fingerprint(spec: Mapping[str, Mapping[str, Any]]) -> str:
    """Return a SHA-256 of the spec values that shape the outputs' content.

    *spec* maps dotted field paths to ``{"value": ..., "source": ...}``; the
    input selection, the output folder and formats and the run control are
    left out, and so are the sources.
    """
    values = {
        path: entry.get("value")
        for path, entry in spec.items()
        if path not in _UNFINGERPRINTED
        and not path.startswith(_UNFINGERPRINTED_PREFIXES)
    }
    canonical = json.dumps(values, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def begin_run(
    store: Store, command: str, spec: Mapping[str, Mapping[str, Any]]
) -> str:
    """Record a run with its command, effective spec and settings fingerprint."""
    return await store.begin_run(
        command, spec=spec, settings_fingerprint=settings_fingerprint(spec)
    )


async def store_artifacts(
    store: Store, texts: Mapping[str, str | None]
) -> dict[str, str]:
    """Store the prompt, schema and context texts of a run by kind.

    Empty and missing texts are skipped. Returns the SHA-256 of each stored
    text by kind.
    """
    stored = {kind: text for kind, text in texts.items() if text}
    digests = await asyncio.gather(
        *(store.store_artifact(kind, text) for kind, text in stored.items())
    )
    return dict(zip(stored, digests, strict=True))


# =============================================================================
# Units and content rows
# =============================================================================


async def plan_pages(
    store: Store,
    lease: Lease,
    pages: Sequence[PlannedUnit],
    *,
    transcription: tuple[str, str],
    summary: tuple[str, str] | None,
) -> int:
    """Create a document's transcription and summary units as ``pending``.

    *transcription* and *summary* are the (model, provider) of each role;
    *summary* None plans no summary units. Existing units are kept. Returns
    the number of units created.
    """
    roles = [(KIND_TRANSCRIPTION, transcription)]
    if summary is not None:
        roles.append((KIND_SUMMARY, summary))
    created = await asyncio.gather(
        *(
            store.plan_units(lease, kind, pages, model=model, provider=provider)
            for kind, (model, provider) in roles
        )
    )
    return sum(created)


def transcription_outcome(text: str | None, error: str | None) -> str:
    """Return a transcription's outcome: ``failed``, ``blank`` or ``ok``."""
    if error is not None:
        return "failed"
    if is_blank_transcription(text):
        return "blank"
    return "ok"


@dataclass(frozen=True)
class SummaryRow:
    """A ``summaries`` row: the structured summary of one page."""

    idx: int
    page: int | None = None
    page_information: Mapping[str, Any] | None = None
    bullet_points: Sequence[str] | None = None
    references: Sequence[Mapping[str, Any]] | None = None


@dataclass(frozen=True)
class CitationRow:
    """A ``citations`` row: one consolidated citation in index order."""

    text: str
    pages: str | None = None
    partial: bool = False
    doi: str | None = None
    url: str | None = None
    metadata: Mapping[str, Any] | None = None


def _json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=str)


async def write_summary(
    store: Store, lease: Lease, result: UnitResult, row: SummaryRow | None
) -> None:
    """Commit a page's ``summaries`` row and its summary unit in one transaction.

    *row* None (a failed call without a placeholder) removes the page's row.
    """
    if result.kind != KIND_SUMMARY or (row is not None and row.idx != result.idx):
        raise ValueError("write_summary takes a summary unit and its own row.")
    doc_id, idx = lease.doc_id, result.idx

    def upsert(connection: sqlite3.Connection) -> None:
        if row is None:
            connection.execute(
                "DELETE FROM summaries WHERE doc_id = ? AND idx = ?", (doc_id, idx)
            )
            return
        connection.execute(
            "INSERT INTO summaries (doc_id, idx, page, page_information, "
            "bullet_points, page_references) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (doc_id, idx) DO UPDATE SET page = excluded.page, "
            "page_information = excluded.page_information, "
            "bullet_points = excluded.bullet_points, "
            "page_references = excluded.page_references",
            (
                doc_id,
                idx,
                row.page,
                _json(row.page_information),
                _json(row.bullet_points),
                _json(row.references),
            ),
        )

    await store.write_unit(lease, result, extra=upsert)


async def write_citations(
    store: Store, lease: Lease, citations: Sequence[CitationRow]
) -> None:
    """Replace a document's citations with *citations*, numbered from 1."""
    doc_id = lease.doc_id
    rows = [
        (
            doc_id,
            position,
            citation.text,
            citation.pages,
            int(citation.partial),
            citation.doi,
            citation.url,
            _json(citation.metadata),
        )
        for position, citation in enumerate(citations, start=1)
    ]

    def replace(connection: sqlite3.Connection) -> None:
        connection.execute("DELETE FROM citations WHERE doc_id = ?", (doc_id,))
        connection.executemany(
            "INSERT INTO citations (doc_id, position, text, pages, partial, doi, "
            "url, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    await store.write(lease, replace)


@dataclass(frozen=True)
class BatchJob:
    """A document's batch work in flight: the run that governs it, the context.

    *run_id* names the ``run --batch`` whose stored spec sets the summary
    model, the formats and OpenAlex for the document's later steps;
    *context* is the item's summary context as it entered the prompt.
    """

    doc_id: int
    run_id: str
    context: str | None = None


async def write_batch_job(store: Store, lease: Lease, context: str | None) -> None:
    """Record the store's run as the one governing the document's batch work."""
    run_id = store.run_id
    if run_id is None:
        raise RuntimeError("write_batch_job needs a begun run")
    doc_id = lease.doc_id

    def upsert(connection: sqlite3.Connection) -> None:
        connection.execute(
            "INSERT INTO batch_jobs (doc_id, run_id, context) VALUES (?, ?, ?) "
            "ON CONFLICT (doc_id) DO UPDATE SET run_id = excluded.run_id, "
            "context = excluded.context",
            (doc_id, run_id, context),
        )

    await store.write(lease, upsert)


def drop_batch_job(connection: sqlite3.Connection, doc_id: int) -> None:
    """Delete a document's batch job inside a write transaction."""
    connection.execute("DELETE FROM batch_jobs WHERE doc_id = ?", (doc_id,))


async def delete_batch_job(store: Store, lease: Lease) -> None:
    """Delete the batch job of the leased document, if it has one."""
    doc_id = lease.doc_id
    await store.write(lease, lambda connection: drop_batch_job(connection, doc_id))


def read_batch_jobs(connection: sqlite3.Connection) -> list[BatchJob]:
    """Return the batch jobs in document order; none before schema version 2."""
    found = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'batch_jobs'"
    ).fetchone()
    if found is None:
        return []
    return [
        BatchJob(int(doc_id), str(run_id), context)
        for doc_id, run_id, context in connection.execute(
            "SELECT doc_id, run_id, context FROM batch_jobs ORDER BY doc_id"
        )
    ]


def _loaded(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def read_pages(
    connection: sqlite3.Connection, doc_id: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return a document's stored transcriptions and summaries in page order.

    Pending units are left out. Each transcription is a page entry as the
    writers take it: ``original_input_order_index``, ``image``,
    ``transcription``, ``page_index`` (the PDF page, when known) and, for a
    failed page, ``error``. Each summary carries the ``summaries`` row's
    fields, its ``outcome``, ``stale`` when its transcription changed and ``error``
    on failure.
    """
    transcriptions: list[dict[str, Any]] = []
    for idx, label, source_index, status, content, error in connection.execute(
        "SELECT idx, label, source_index, status, content, error FROM units "
        "WHERE doc_id = ? AND kind = ? AND status != 'pending' ORDER BY idx",
        (doc_id, KIND_TRANSCRIPTION),
    ):
        entry: dict[str, Any] = {
            "original_input_order_index": int(idx),
            "image": label,
            "transcription": content if content is not None else "",
        }
        if isinstance(source_index, int):
            entry["page_index"] = source_index
        if status == "failed":
            entry["error"] = error or "failed"
        transcriptions.append(entry)
    summaries: list[dict[str, Any]] = []
    for (
        idx,
        label,
        status,
        stale,
        outcome,
        error,
        page,
        info,
        bullets,
        references,
    ) in connection.execute(
        "SELECT u.idx, u.label, u.status, u.stale, u.outcome, u.error, s.page, "
        "s.page_information, s.bullet_points, s.page_references FROM units AS u "
        "JOIN summaries AS s ON s.doc_id = u.doc_id AND s.idx = u.idx "
        "WHERE u.doc_id = ? AND u.kind = ? AND u.status != 'pending' "
        "ORDER BY u.idx",
        (doc_id, KIND_SUMMARY),
    ):
        summary: dict[str, Any] = {
            "original_input_order_index": int(idx),
            "image_filename": label,
            "outcome": outcome,
            "stale": bool(stale),
            "page": page,
            "page_information": _loaded(info),
            "bullet_points": _loaded(bullets),
            "references": _loaded(references),
        }
        if status == "failed":
            summary["error"] = error or "failed"
        summaries.append(summary)
    return transcriptions, summaries


def read_citations(connection: sqlite3.Connection, doc_id: int) -> list[CitationRow]:
    """Return a document's citations in index order."""
    return [
        CitationRow(
            text=str(text),
            pages=pages,
            partial=bool(partial),
            doi=doi,
            url=url,
            metadata=_loaded(metadata),
        )
        for text, pages, partial, doi, url, metadata in connection.execute(
            "SELECT text, pages, partial, doi, url, metadata FROM citations "
            "WHERE doc_id = ? ORDER BY position",
            (doc_id,),
        )
    ]


# =============================================================================
# Resume classification
# =============================================================================


class ItemState(StrEnum):
    """What the store holds for an item, as resume sees it."""

    NONE = "none"
    COMPLETE = "complete"
    PARTIAL = "partial"
    TRANSCRIPTION_ONLY = "transcription_only"
    UNSTORED = "unstored"
    BLOCKED = "blocked"
    REFUSED = "refused"
    REDO = "redo"


class InputMismatchError(ValueError):
    """The stored document belongs to another input with the same name."""


@dataclass(frozen=True)
class Classification:
    """The resume state of one item.

    *units* are the units to process: transcription and summary units of a
    partial item, summary units of a ``TRANSCRIPTION_ONLY`` item (summary
    units not yet planned included). *render* asks a complete item to
    re-render its files without model calls; *missing* lists those files
    absent on disk. *reset* asks to reset every unit first, since the input
    changed since they were stored. *note* records a model change, which
    resumes. *leased_by* names the run whose lease blocks the item and
    *lease_until* its expiry in seconds since the epoch; both are None for
    an item blocked by a batch submission.
    """

    state: ItemState
    name: str
    doc_id: int | None = None
    units: tuple[UnitKey, ...] = ()
    render: bool = False
    missing: tuple[Path, ...] = ()
    reset: bool = False
    reason: str = ""
    note: str | None = None
    leased_by: str | None = None
    lease_until: float | None = None

    def indices(self, kind: str) -> tuple[int, ...]:
        """Return the indices of the units of *kind* to process."""
        return tuple(unit.idx for unit in self.units if unit.kind == kind)


@dataclass(frozen=True)
class _Details:
    """What classification compares of one document.

    *schemas* maps each unit kind to the recorded schema hash of each done
    unit whose schema is known (:func:`unit_schemas`).
    """

    input_path: str | None
    input_sha256: str | None
    models: Mapping[str, tuple[str, ...]]
    units: Mapping[str, Mapping[int, tuple[str, int]]]
    outputs: Mapping[str, int]
    schemas: Mapping[str, Mapping[int, str]] = dataclasses.field(default_factory=dict)


def _nonempty(path: Path) -> bool:
    try:
        return path.stat().st_size > 0
    except OSError:
        return False


def _path_key(path: Path, base: Path) -> str:
    """Return the ``outputs`` key of *path* in the resolved folder *base*."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(base).as_posix()
    except ValueError:
        return str(resolved)


def _normalized(path: Path | str) -> str:
    return os.path.normcase(str(Path(path).resolve()))


@dataclass(frozen=True)
class _Stored:
    """What classification reads of one stored document."""

    resume: ResumeState
    details: _Details


_IN_JSON = "IN (SELECT value FROM json_each(?))"
_FOLDER_DOCUMENTS = f"""
SELECT doc_id, name, status, input_path, input_sha256, image_settings,
    lease_run_id, lease_until
FROM documents WHERE name {_IN_JSON}
"""
_FOLDER_UNITS = f"""
SELECT doc_id, kind, idx, status, stale, model FROM units
WHERE doc_id {_IN_JSON} ORDER BY doc_id, kind, idx
"""
_FOLDER_BLOCKED = f"""
SELECT DISTINCT r.doc_id, r.kind, r.idx FROM submission_requests AS r
JOIN submissions AS s ON s.submission_id = r.submission_id
WHERE r.doc_id {_IN_JSON}
AND s.status IN ({", ".join("?" for _ in BLOCKING_SUBMISSIONS)})
ORDER BY r.doc_id, r.kind, r.idx
"""
_FOLDER_OUTPUTS = f"SELECT doc_id, path, stale FROM outputs WHERE doc_id {_IN_JSON}"


def _image_value(value: Any) -> Any:
    """Decode a stored image-settings record as the store's reads do."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _read_stored(
    connection: sqlite3.Connection, names: Sequence[str]
) -> dict[str, _Stored]:
    """Read the documents *names* with their units, batch holds and outputs.

    Each table is read once for all documents. The result holds, per
    document, the :class:`ResumeState` that
    :meth:`~autoexcerpter.common.store.Store.resume_state` returns and the
    details classification compares with the request.
    """
    documents = connection.execute(_FOLDER_DOCUMENTS, (json.dumps(names),)).fetchall()
    ids = json.dumps([int(row[0]) for row in documents])
    units: dict[int, dict[str, dict[int, tuple[str, int]]]] = {}
    models: dict[int, set[tuple[str, str]]] = {}
    statuses: dict[int, dict[str, list[UnitKey]]] = {}
    pairs: dict[tuple[str, int], tuple[str, int]] = {}
    for doc_id, kind, idx, status, stale, model in connection.execute(
        _FOLDER_UNITS, (ids,)
    ):
        key = UnitKey(int(doc_id), str(kind), int(idx))
        pair = (str(status), int(stale))
        pair = pairs.setdefault(pair, pair)
        units.setdefault(key.doc_id, {}).setdefault(key.kind, {})[key.idx] = pair
        statuses.setdefault(key.doc_id, {}).setdefault(pair[0], []).append(key)
        if pair[0] != "pending":
            models.setdefault(key.doc_id, set()).add((key.kind, str(model)))
    blocked: dict[int, list[UnitKey]] = {}
    for doc_id, kind, idx in connection.execute(
        _FOLDER_BLOCKED, (ids, *BLOCKING_SUBMISSIONS)
    ):
        blocked.setdefault(int(doc_id), []).append(
            UnitKey(int(doc_id), str(kind), int(idx))
        )
    outputs: dict[int, dict[str, int]] = {}
    for doc_id, path, stale in connection.execute(_FOLDER_OUTPUTS, (ids,)):
        outputs.setdefault(int(doc_id), {})[str(path)] = int(stale)
    schemas = unit_schemas(connection, [int(row[0]) for row in documents])

    stored: dict[str, _Stored] = {}
    for row in documents:
        doc_id = int(row[0])
        held = statuses.get(doc_id, {})
        kinds: dict[str, list[str]] = {}
        for kind, model in sorted(models.get(doc_id, ())):
            kinds.setdefault(kind, []).append(model)
        resume = ResumeState(
            doc_id=doc_id,
            name=str(row[1]),
            status=str(row[2]),
            counts={status: len(keys) for status, keys in held.items()},
            pending=tuple(held.get("pending", ())),
            failed=tuple(held.get("failed", ())),
            blocked=tuple(blocked.get(doc_id, ())),
            image_settings=_image_value(row[5]),
            lease_run_id=row[6],
            lease_until=row[7],
        )
        details = _Details(
            input_path=row[3],
            input_sha256=row[4],
            models={kind: tuple(names) for kind, names in kinds.items()},
            units=units.get(doc_id, {}),
            outputs=outputs.get(doc_id, {}),
            schemas=schemas.get(doc_id, {}),
        )
        stored[resume.name] = _Stored(resume, details)
    return stored


# =============================================================================
# Schema identity
# =============================================================================

SCHEMA_SHA256_KEYS: Final[Mapping[str, str]] = {
    KIND_TRANSCRIPTION: "transcription_schema_sha256",
    KIND_SUMMARY: "summary_schema_sha256",
}
"""The ``runs.spec`` entry that records the schema hash of each unit kind."""

UNKNOWN_SCHEMA_OUTCOMES: Final = frozenset({"placeholder", "blank"})
"""Summary outcomes written without a request; their schema is unknown."""

_UNIT_RUNS = f"""
SELECT u.doc_id, u.kind, u.idx, u.outcome, COALESCE(s.run_id, u.run_id)
FROM units AS u
LEFT JOIN responses AS r ON r.response_id = u.response_id
LEFT JOIN submissions AS s ON s.submission_id = r.submission_id
WHERE u.doc_id {_IN_JSON} AND u.status = 'done'
"""
_RUN_SPECS = f"SELECT run_id, spec FROM runs WHERE run_id {_IN_JSON}"

_STAGE_DONE: Final[Mapping[str, str]] = {
    KIND_TRANSCRIPTION: "transcribed",
    KIND_SUMMARY: "summarized",
}


def unit_states(units: Iterable[UnitRow]) -> dict[str, dict[int, tuple[str, int]]]:
    """Return the ``(status, stale)`` of each unit, by unit kind and page."""
    states: dict[str, dict[int, tuple[str, int]]] = {}
    for unit in units:
        states.setdefault(unit.kind, {})[unit.idx] = (unit.status, int(unit.stale))
    return states


def schema_record(hashes: Mapping[str, str | None]) -> dict[str, dict[str, str]]:
    """Return the ``runs.spec`` entries of the schemas a run uses.

    *hashes* maps a unit kind to the ``artifacts.sha256`` of the schema text
    the run stores for it; a kind mapped to None uses no schema and gets no
    entry.
    """
    return {
        SCHEMA_SHA256_KEYS[kind]: {"value": sha, "source": "computed"}
        for kind, sha in hashes.items()
        if sha
    }


def _recorded(spec: Any) -> dict[str, str]:
    """Return the schema hash of each unit kind that a stored run spec records."""
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except json.JSONDecodeError:
            return {}
    if not isinstance(spec, Mapping):
        return {}
    found: dict[str, str] = {}
    for kind, key in SCHEMA_SHA256_KEYS.items():
        entry = spec.get(key)
        value = entry.get("value") if isinstance(entry, Mapping) else None
        if isinstance(value, str) and value:
            found[kind] = value
    return found


def unit_schemas(
    connection: sqlite3.Connection, doc_ids: Sequence[int]
) -> dict[int, dict[str, dict[int, str]]]:
    """Return the schema hash of each done unit of the documents *doc_ids*.

    A unit's schema is the hash recorded by the run that sent its request:
    ``units.run_id`` for a synchronous unit, ``submissions.run_id`` (through
    ``units.response_id`` and ``responses.submission_id``) for a batch unit.
    The result maps document, unit kind and page to the hash; a unit whose
    run recorded none, or a summary written without a request (outcome
    ``placeholder`` or ``blank``), is left out, its schema unknown.
    """
    rows = connection.execute(_UNIT_RUNS, (json.dumps(list(doc_ids)),)).fetchall()
    runs = sorted({str(row[4]) for row in rows if row[4] is not None})
    recorded = {
        str(run_id): _recorded(spec)
        for run_id, spec in connection.execute(_RUN_SPECS, (json.dumps(runs),))
    }
    found: dict[int, dict[str, dict[int, str]]] = {}
    for doc_id, kind, idx, outcome, run_id in rows:
        if kind == KIND_SUMMARY and outcome in UNKNOWN_SCHEMA_OUTCOMES:
            continue
        sha = recorded.get(str(run_id), {}).get(str(kind))
        if sha is not None:
            found.setdefault(int(doc_id), {}).setdefault(str(kind), {})[int(idx)] = sha
    return found


def run_writes(
    units: Mapping[str, Mapping[int, tuple[str, int]]],
    *,
    summarize: bool,
    selected: Iterable[int] | None = None,
    reset: Iterable[int] = (),
) -> dict[str, frozenset[int]]:
    """Return the pages whose units a run writes, by unit kind.

    *units* maps each kind to the ``(status, stale)`` of each page. The run
    works the *selected* pages (None: every page). It transcribes those whose
    transcription is not done or is among the *reset* pages that
    ``--retranscribe`` makes pending; when it summarizes, it summarizes the
    pages it transcribes and those whose summary is not done or stale.
    """
    transcriptions = units.get(KIND_TRANSCRIPTION, {})
    summaries = units.get(KIND_SUMMARY, {})
    pages = set(transcriptions) | set(summaries)
    chosen = pages if selected is None else pages & set(selected)
    again = set(reset)
    transcribe = frozenset(
        idx
        for idx in chosen
        if idx in again or transcriptions.get(idx, ("pending", 0))[0] != "done"
    )
    summarized: frozenset[int] = frozenset()
    if summarize:
        summarized = frozenset(
            idx
            for idx in chosen
            if idx in transcribe or summaries.get(idx, ("pending", 0)) != ("done", 0)
        )
    return {KIND_TRANSCRIPTION: transcribe, KIND_SUMMARY: summarized}


def changed_schema(
    units: Mapping[str, Mapping[int, tuple[str, int]]],
    schemas: Mapping[str, Mapping[int, str]],
    current: Mapping[str, str | None],
    writes: Mapping[str, Iterable[int]],
    *,
    independent: bool = False,
) -> str | None:
    """Return the unit kind whose schemas a run would mix, else None.

    A kind mixes when the run writes units of it (*writes*) while a done unit
    of it that the run leaves in place has a recorded hash (*schemas*, see
    :func:`unit_schemas`) other than the run's (*current*). A kind the run
    sends without a schema (*current* None or absent) and a done unit of
    unknown schema never mix. With *independent* decisions, any one of
    several proposed pages can be accepted while all the others stay.
    """
    for kind in UNIT_KINDS:
        sha = current.get(kind)
        written = set(writes.get(kind, ()))
        if not sha or not written:
            continue
        recorded = schemas.get(kind, {})
        for idx, (status, _stale) in units.get(kind, {}).items():
            if (
                status == "done"
                and (idx not in written or (independent and len(written) > 1))
                and recorded.get(idx, sha) != sha
            ):
                return kind
    return None


def schema_refusal(name: str, kind: str) -> str:
    """Return the reason a document whose *kind* schema changed is refused."""
    return (
        f"The {kind} schema changed for '{name}' since its done pages were "
        f"{_STAGE_DONE[kind]}. Skipping it; use --force without --pages to "
        f"process the whole document again with the current schema, or restore "
        f"the earlier schema, whose text {DATABASE_NAME} keeps in its artifacts."
    )


def _model_note(
    name: str, details: _Details, models: Mapping[str, str | None], derived: bool
) -> str | None:
    changes = []
    for kind, model in models.items():
        earlier = [used for used in details.models.get(kind, ()) if used != model]
        if model is not None and earlier:
            changes.append(
                f"{kind} units of {', '.join(earlier)}; this run uses {model}"
            )
    if not changes and derived:
        model = models.get(KIND_TRANSCRIPTION)
        changes.append(
            f"{KIND_TRANSCRIPTION} units of another model; this run uses "
            f"{model or 'another model'}"
        )
    if not changes:
        return None
    return f"{MODEL_NOTE_PREFIX} '{name}' holds " + "; ".join(changes) + "."


def _check_input(name: str, details: _Details, input_path: Path | None) -> None:
    recorded = details.input_path
    if input_path is None or not recorded:
        return
    if _normalized(recorded) == _normalized(input_path):
        return
    if Path(recorded).exists():
        raise InputMismatchError(
            f"'{name}' in this output folder belongs to {recorded}, but this run "
            f"would write {input_path} there under the same name. Choose another "
            "--output for one of them."
        )


def _work(
    doc_id: int, details: _Details, summarize: bool
) -> tuple[tuple[UnitKey, ...], tuple[UnitKey, ...]]:
    """Return the transcription and summary units to process.

    A page transcribed again is summarized again; so is a page whose summary
    is missing, pending, failed or stale.
    """
    transcriptions = details.units.get(KIND_TRANSCRIPTION, {})
    redo = {idx for idx, (status, _) in transcriptions.items() if status != "done"}
    transcribe = tuple(UnitKey(doc_id, KIND_TRANSCRIPTION, idx) for idx in sorted(redo))
    if not summarize:
        return transcribe, ()
    summaries = details.units.get(KIND_SUMMARY, {})
    summarize_units = tuple(
        UnitKey(doc_id, KIND_SUMMARY, idx)
        for idx in sorted(transcriptions.keys() | summaries.keys())
        if idx in redo or summaries.get(idx, ("pending", 0)) != ("done", 0)
    )
    return transcribe, summarize_units


@dataclass(frozen=True)
class ResumeRequest:
    """What this run brings to the classification of one item.

    *outputs* are the item's rendered files for this run's formats.
    *image_settings* is this
    run's image-settings record, *model* and *summary_model* the models of
    the two roles; *summarize* False leaves summary units out.
    *settings_for* returns the record this run's image options give another
    model, named by its ``provider`` and ``model_name``, or None when they do
    not resolve. *schemas* maps each unit kind to the hash of the schema this
    run sends it with (None or absent: none); *pages* is the run's
    ``--pages`` range and *retranscribe* its ``--retranscribe``, which decide
    the units it writes (:func:`run_writes`).
    """

    outputs: Sequence[Path] = ()
    input_path: Path | None = None
    input_sha256: str | None = None
    image_settings: Mapping[str, Any] | None = None
    model: str | None = None
    summary_model: str | None = None
    summarize: bool = True
    settings_for: Callable[[str, str], Mapping[str, Any] | None] | None = None
    schemas: Mapping[str, str | None] = dataclasses.field(default_factory=dict)
    pages: PageRange | None = None
    retranscribe: bool = False

    def writes(
        self, units: Mapping[str, Mapping[int, tuple[str, int]]]
    ) -> dict[str, frozenset[int]]:
        """Return the pages whose units this run writes in a document of *units*.

        ``--retranscribe`` makes the transcriptions of the selected pages
        pending first.
        """
        count = len(units.get(KIND_TRANSCRIPTION, {}))
        selected = self.pages.resolve(count) if self.pages is not None else None
        reset: Iterable[int] = ()
        if self.retranscribe:
            reset = selected if selected is not None else range(count)
        return run_writes(
            units, summarize=self.summarize, selected=selected, reset=reset
        )


def lease_reason(holder: str | None, until: float | None) -> str:
    """Name the run that leases a document and when its lease expires.

    *until* is the expiry in seconds since the epoch, shown in local time.
    """
    reason = f"leased by run {holder or 'unknown'}"
    if until is not None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(until))
        reason += f" until {stamp}"
    return reason


def _leased_elsewhere(
    resume: ResumeState, holder: str | None, now: float | None
) -> bool:
    moment = time.time() if now is None else now
    return (
        resume.lease_run_id is not None
        and resume.lease_run_id != holder
        and resume.lease_until is not None
        and resume.lease_until > moment
    )


def _blocked(resume: ResumeState, leased: bool) -> str | None:
    if leased:
        return lease_reason(resume.lease_run_id, resume.lease_until)
    if resume.blocked:
        return (
            f"{len(resume.blocked)} unit(s) await an open or unresolved batch "
            "submission"
        )
    return None


def _image_check(recorded: Any, request: ResumeRequest) -> tuple[list[str], bool]:
    """Return the changed user image settings and whether derived keys differ.

    After a change of model the recorded settings are compared with those
    this run's options give the recorded model, so the defaults of another
    model family's section do not count as changed settings.
    """
    if not isinstance(recorded, Mapping) or request.image_settings is None:
        return [], False
    before = _plain(recorded)
    current = _plain(request.image_settings)

    def differing(other: dict[str, Any]) -> list[str]:
        return changed_image_settings(before, other, model_derived_keys(before, other))

    changed = differing(current)
    provider, model = before.get("provider"), before.get("model_name")
    if (
        changed
        and request.settings_for is not None
        and isinstance(provider, str)
        and isinstance(model, str)
        and (provider, model) != (current.get("provider"), current.get("model_name"))
    ):
        replayed = request.settings_for(provider, model)
        if replayed is not None:
            changed = differing(_plain(replayed))
    return changed, not changed and before != current


def image_changes(recorded: Any, request: ResumeRequest) -> list[str]:
    """Return the user image settings of *request* that differ from *recorded*.

    The comparison is the one that refuses an item with transcription work:
    the keys derived from the model are left out after a change of model.
    """
    return _image_check(recorded, request)[0]


def _complete(
    base: Path, name: str, doc_id: int, details: _Details, request: ResumeRequest
) -> Classification:
    outputs = request.outputs
    missing = tuple(output for output in outputs if not output.is_file())
    # A file without a row was not rendered from this store; rendering it
    # lets the overwrite guard keep it with a warning or record it.
    stale = any(details.outputs.get(_path_key(output, base)) != 0 for output in outputs)
    render = bool(missing) or stale
    reason = "all units stored"
    if render:
        reason += "; its files are rendered again"
    return Classification(
        ItemState.COMPLETE,
        name,
        doc_id,
        render=render,
        missing=missing,
        reason=reason,
    )


def classify(
    root: Path,
    name: str,
    request: ResumeRequest | None = None,
    *,
    holder: str | None = None,
    now: float | None = None,
) -> Classification:
    """Classify item *name* of output folder *root* from the store; never write.

    An item without stored units but with rendered files of *request* is
    ``UNSTORED``. The request's input path is compared with the
    stored one before the run touches the document: another input that still
    exists raises :class:`InputMismatchError`. A changed input hash resets
    the document. A lease held by another run than *holder* that has not
    expired at *now* blocks the item, as an open or unresolved batch
    submission does.

    Pending and failed units are processed again; when summarizing, so are
    summary units that are missing or stale. Transcription work makes the
    item partial, summary work alone ``TRANSCRIPTION_ONLY``. A changed user
    image setting (the keys derived from the model left out) refuses an item
    with transcription work; a changed model alone resumes with a note. A
    run that would write units of a kind while leaving in place a done unit
    of that kind made under another recorded schema is refused
    (:func:`changed_schema`); units of unknown schema never refuse.
    Raises the store's errors for a database that is not a current store,
    newer or unreadable.
    """
    return read_folder(root, (name,)).classify(name, request, holder=holder, now=now)


class FolderState:
    """The stored state of the named documents of one output folder.

    :func:`read_folder` reads it with one schema check and one read-only
    connection; classifying its items and the plan's further reads of their
    documents then open the database no more.
    """

    def __init__(
        self, root: Path, names: frozenset[str], stored: Mapping[str, _Stored]
    ) -> None:
        self._names = names
        self._stored = stored
        self._base = Path(root).resolve()

    def _document(self, name: str) -> _Stored | None:
        if name not in self._names:
            raise KeyError(f"'{name}' was not read with this folder.")
        return self._stored.get(name)

    def resume_state(self, name: str) -> ResumeState | None:
        """Return what resume needs of document *name*; None when it is unknown."""
        stored = self._document(name)
        return stored.resume if stored is not None else None

    def doc_id(self, name: str) -> int | None:
        """Return the id of document *name*; None when it is unknown."""
        stored = self._document(name)
        return stored.resume.doc_id if stored is not None else None

    def input_sha256(self, name: str) -> str | None:
        """Return the input hash recorded for document *name*, if any."""
        stored = self._document(name)
        return stored.details.input_sha256 if stored is not None else None

    def units(self, name: str) -> Mapping[str, Mapping[int, tuple[str, int]]]:
        """Return the ``(status, stale)`` of each unit, by unit kind and page."""
        stored = self._document(name)
        return stored.details.units if stored is not None else {}

    def schemas(self, name: str) -> Mapping[str, Mapping[int, str]]:
        """Return the known schema hashes of *name* (:func:`unit_schemas`)."""
        stored = self._document(name)
        return stored.details.schemas if stored is not None else {}

    def transcribed(self, name: str) -> frozenset[int]:
        """Return the indices of the done transcription units of *name*."""
        stored = self._document(name)
        if stored is None:
            return frozenset()
        units = stored.details.units.get(KIND_TRANSCRIPTION, {})
        return frozenset(idx for idx, (status, _) in units.items() if status == "done")

    def classify(
        self,
        name: str,
        request: ResumeRequest | None = None,
        *,
        holder: str | None = None,
        now: float | None = None,
    ) -> Classification:
        """Classify item *name* as :func:`classify` does; never write."""
        return _classified(
            self._base,
            name,
            self._document(name),
            request if request is not None else ResumeRequest(),
            holder,
            now,
        )


def read_folder(root: Path, names: Iterable[str]) -> FolderState:
    """Read the stored state of the documents *names* of output folder *root*.

    The schema is checked once and every document is read over one
    read-only connection; a name without a document is classified as
    unknown. Raises the store's errors for a database that is not a current
    store, newer or unreadable.
    """
    wanted = sorted(set(names))
    state = _schema(root)
    stored: dict[str, _Stored] = {}
    if state.exists and not state.empty and wanted:
        stored = read(state.path, lambda connection: _read_stored(connection, wanted))
    return FolderState(root, frozenset(wanted), stored)


def _classified(
    base: Path,
    name: str,
    stored: _Stored | None,
    request: ResumeRequest,
    holder: str | None,
    now: float | None,
) -> Classification:
    """Classify item *name* from its *stored* document in resolved folder *base*."""
    resume = stored.resume if stored is not None else None
    doc_id = resume.doc_id if resume is not None else None
    if resume is None or not resume.counts:
        if resume is not None and _leased_elsewhere(resume, holder, now):
            return Classification(
                ItemState.BLOCKED,
                name,
                doc_id,
                reason=lease_reason(resume.lease_run_id, resume.lease_until),
                leased_by=resume.lease_run_id,
                lease_until=resume.lease_until,
            )
        present = [file for file in request.outputs if _nonempty(file)]
        if present:
            return Classification(
                ItemState.UNSTORED,
                name,
                doc_id,
                reason=(
                    f"{present[0].name} exists without units in {DATABASE_NAME}; "
                    "--force processes it again"
                ),
            )
        return Classification(ItemState.NONE, name, doc_id, reason="no stored units")
    assert doc_id is not None and stored is not None

    details = stored.details
    _check_input(name, details, request.input_path)
    leased = _leased_elsewhere(resume, holder, now)
    blocked = _blocked(resume, leased)
    if blocked is not None:
        return Classification(
            ItemState.BLOCKED,
            name,
            doc_id,
            reason=blocked,
            leased_by=resume.lease_run_id if leased else None,
            lease_until=resume.lease_until if leased else None,
        )
    if (
        request.input_sha256 is not None
        and details.input_sha256 is not None
        and request.input_sha256 != details.input_sha256
    ):
        return Classification(
            ItemState.NONE,
            name,
            doc_id,
            reset=True,
            reason="the input changed since its units were stored",
        )

    changed, derived = _image_check(resume.image_settings, request)
    models = {KIND_TRANSCRIPTION: request.model}
    if request.summarize:
        models[KIND_SUMMARY] = request.summary_model
    note = _model_note(name, details, models, derived)

    transcribe, summarize_units = _work(doc_id, details, request.summarize)
    if not transcribe and not summarize_units:
        complete = _complete(base, name, doc_id, details, request)
        return dataclasses.replace(complete, note=note)
    if transcribe and changed:
        return Classification(
            ItemState.REFUSED,
            name,
            doc_id,
            reason=(
                f"Image settings changed: {', '.join(changed)}. Skipping "
                f"'{name}'; use --force to replace the existing run."
            ),
        )
    stage = changed_schema(
        details.units, details.schemas, request.schemas, request.writes(details.units)
    )
    if stage is not None:
        return Classification(
            ItemState.REFUSED, name, doc_id, reason=schema_refusal(name, stage)
        )
    total = len(details.units.get(KIND_TRANSCRIPTION, {}))
    if not transcribe:
        return Classification(
            ItemState.TRANSCRIPTION_ONLY,
            name,
            doc_id,
            units=summarize_units,
            reason=f"{len(summarize_units)} of {total} page summaries to make",
            note=note,
        )
    return Classification(
        ItemState.PARTIAL,
        name,
        doc_id,
        units=transcribe + summarize_units,
        reason=(
            f"{len(transcribe)} of {total} pages to transcribe, "
            f"{len(summarize_units)} summaries to make"
        ),
        note=note,
    )
