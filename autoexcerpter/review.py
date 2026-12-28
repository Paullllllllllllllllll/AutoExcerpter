"""Decide on page candidates: accept, reject or restore them page by page.

:func:`decide` applies one action to the named pages of one database. The
changes of a document go into one transaction under its lease; the files the
document was rendered in are written again afterwards. Every page is checked
on its own, and one that cannot be changed is refused while the others go
ahead:

- ``accept`` puts the open candidate in place of the stored page. It is
  refused when the stored page changed since the candidate was made, or when
  the input file no longer has the hash of the stored pages.
- ``reject`` closes the open candidate; nothing else changes.
- ``restore`` puts back the page that the last acceptance replaced, with the
  very values it had. It is refused when the page changed since. A page
  accepted several times goes back one step at a time.

No action calls a model or OpenAlex.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from autoexcerpter.common.contract import ExitCode
from autoexcerpter.common.selection import PageRange
from autoexcerpter.common.store import (
    DocumentRow,
    Lease,
    LeaseLostError,
    Store,
)
from autoexcerpter.output.candidates import (
    COMPONENT,
    Candidate,
    CitationChange,
    Snapshot,
    current_page,
    finish_changes,
    mark_decided,
    read_candidates,
    replace_pages,
)
from autoexcerpter.output.render import render_leased
from autoexcerpter.output.store import (
    KIND_TRANSCRIPTION,
    open_store,
    read_only_connection,
    read_store,
)
from autoexcerpter.pipeline.item import input_sha256
from autoexcerpter.pipeline.types import ItemSpec

__all__ = ["ACTIONS", "Decided", "Decision", "Refused", "decide", "listed"]

ACTIONS: Mapping[str, tuple[str, str]] = {
    "accept": ("open", "accepted"),
    "reject": ("open", "rejected"),
    "restore": ("accepted", "restored"),
}
"""The status each action needs and the one it leaves."""


@dataclass(frozen=True)
class Decided:
    """A candidate an action applied to, or would apply to in a dry run."""

    document: str
    candidate: Candidate


@dataclass(frozen=True)
class Refused:
    """A page an action left alone; *page* is None for a whole document."""

    document: str
    page: int | None
    reason: str


@dataclass
class Decision:
    """What an action did: pages, files and warnings."""

    decided: list[Decided] = field(default_factory=list)
    refused: list[Refused] = field(default_factory=list)
    written: list[Path] = field(default_factory=list)
    kept: list[Path] = field(default_factory=list)
    stale: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> ExitCode:
        """1 when a page was refused or a file could not be written, else 0."""
        failed = self.refused or self.stale
        return ExitCode.FAILURE if failed else ExitCode.OK


def _pages(root: Path, document: DocumentRow, pages: PageRange) -> list[int]:
    store = read_store(root)
    units = store.units(document.doc_id, kind=KIND_TRANSCRIPTION) if store else []
    return pages.resolve(max((unit.idx + 1 for unit in units), default=0))


def listed(
    root: Path, documents: Sequence[DocumentRow], pages: PageRange | None
) -> list[Decided]:
    """Return the candidates of *documents*, of *pages* when given."""
    return [
        Decided(document.name, candidate)
        for document in documents
        for candidate in read_candidates(
            root,
            document.doc_id,
            None if pages is None else _pages(root, document, pages),
        )
    ]


async def decide(
    root: Path,
    documents: Sequence[DocumentRow],
    pages: PageRange,
    action: str,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> Decision:
    """Apply *action* to *pages* of *documents* in the store of folder *root*.

    *force* also replaces rendered files that were changed outside the tool.
    A dry run checks every page and changes nothing. A real one is recorded as
    a run with the command ``candidates``.

    Raises:
        StoreError: The database is versionless, newer or unreadable.
    """
    decision = Decision()
    if dry_run:
        for document in documents:
            chosen = _choose(root, document, pages, action, decision)
            with read_only_connection(root) as connection:
                _checked(connection, document, chosen, action, decision)
        return decision
    async with open_store(root, extra=(COMPONENT,)) as store:
        await store.begin_run(
            "candidates",
            spec={
                "action": {"value": action, "source": "flag"},
                "documents": {
                    "value": [document.name for document in documents],
                    "source": "flag",
                },
                "pages": {"value": pages.raw, "source": "flag"},
            },
        )
        code = ExitCode.FAILURE
        try:
            for document in documents:
                await _decide_document(
                    store, root, document, pages, action, force, decision
                )
            code = decision.exit_code
        finally:
            await store.end_run(code)
    return decision


async def _decide_document(
    store: Store,
    root: Path,
    document: DocumentRow,
    pages: PageRange,
    action: str,
    force: bool,
    decision: Decision,
) -> None:
    lease = await store.acquire(document.doc_id)
    if lease is None:
        decision.refused.append(
            Refused(document.name, None, "another run holds its lease")
        )
        return
    try:
        chosen = _choose(root, document, pages, action, decision)
        with read_only_connection(root) as connection:
            ready = _checked(connection, document, chosen, action, decision)
        if not ready:
            return
        change = await store.write(
            lease, lambda connection: _apply(connection, store, ready, action)
        )
        if change.unsettled:
            decision.warnings.append(
                f"'{document.name}': {change.unsettled} citation(s) of the changed "
                "pages do not match their rows in the citation index, which were "
                "left as they are."
            )
        if action != "reject":
            await _render(store, lease, document, force, decision)
    except LeaseLostError as exc:
        decision.refused.append(
            Refused(document.name, None, f"its lease was lost: {exc}")
        )
    finally:
        with contextlib.suppress(sqlite3.Error):
            await store.release(lease)


def _choose(
    root: Path,
    document: DocumentRow,
    pages: PageRange,
    action: str,
    decision: Decision,
) -> list[Candidate]:
    """Return the candidate of each page the action needs, the latest one.

    A named page without one is refused. An open range such as ``1-`` takes
    whatever has a candidate, and is refused only when no page has one.
    """
    needed, _ = ACTIONS[action]
    selected = _pages(root, document, pages)
    latest = {
        candidate.idx: candidate
        for candidate in read_candidates(root, document.doc_id, selected)
        if candidate.status == needed
    }
    reason = f"no {needed} candidate"
    if not selected:
        reason = "--pages names none of its pages"
    if not latest and (not selected or _is_open_ended(pages)):
        decision.refused.append(Refused(document.name, None, reason))
    elif not _is_open_ended(pages):
        decision.refused.extend(
            Refused(document.name, idx + 1, reason)
            for idx in selected
            if idx not in latest
        )
    return [latest[idx] for idx in sorted(latest)]


def _is_open_ended(pages: PageRange) -> bool:
    return bool(pages.first_n or pages.last_n) or any(
        end >= 2**31 - 1 for _, end in pages.spans
    )


def _checked(
    connection: sqlite3.Connection,
    document: DocumentRow,
    chosen: Sequence[Candidate],
    action: str,
    decision: Decision,
) -> list[Candidate]:
    """Return the candidates the action may apply to; refuse the others."""
    changed = _input_changed(document) if action == "accept" and chosen else None
    ready: list[Candidate] = []
    for candidate in chosen:
        reason = None
        if action == "accept":
            reason = changed
            if candidate.input_sha256 != document.input_sha256:
                reason = "the document was stored again from another input"
        if action != "reject" and reason is None:
            expected = candidate.stored if action == "accept" else candidate.replacement
            page = current_page(connection, candidate.doc_id, candidate.idx)
            if not _equal(page, expected):
                moment = "made" if action == "accept" else "accepted"
                reason = f"the stored page changed after its candidate was {moment}"
        if reason is None:
            ready.append(candidate)
            decision.decided.append(Decided(document.name, candidate))
        else:
            decision.refused.append(Refused(document.name, candidate.idx + 1, reason))
    return ready


def _equal(page: Snapshot, expected: Snapshot) -> bool:
    """Whether *page* holds every value of the snapshot *expected*.

    A column that a later version adds to the store does not count.
    """
    for part, columns in expected.items():
        row = page.get(part)
        if columns is None or row is None:
            if columns is not row:
                return False
        elif any(row.get(name) != value for name, value in columns.items()):
            return False
    return True


def _input_changed(document: DocumentRow) -> str | None:
    """Return why the input file is not the one the pages were made from."""
    if document.input_path is None:
        return "the document records no input file to compare"
    path = Path(document.input_path)
    kind = "pdf" if document.kind == "pdf" else "image_folder"
    if not path.exists():
        return f"its input {path} is missing, so its SHA-256 cannot be compared"
    if input_sha256(ItemSpec(kind, path)) != document.input_sha256:
        return f"its input {path} no longer has the stored SHA-256"
    return None


def _apply(
    connection: sqlite3.Connection,
    store: Store,
    candidates: Sequence[Candidate],
    action: str,
) -> CitationChange:
    """Write the action for the *candidates* of one document in one transaction."""
    _, status = ACTIONS[action]
    change = CitationChange()
    if action != "reject":
        doc_id = candidates[0].doc_id
        accept = action == "accept"
        change = replace_pages(
            connection,
            doc_id,
            {c.idx: c.candidate if accept else c.stored for c in candidates},
            known=None if accept else [row for c in candidates for row in c.citations],
        )
        finish_changes(connection, store, doc_id)
    for candidate in candidates:
        previous = change.previous if action == "accept" else None
        mark_decided(connection, store, candidate, status, previous)
    return change


async def _render(
    store: Store, lease: Lease, document: DocumentRow, force: bool, decision: Decision
) -> None:
    """Write the document's registered files again."""
    if not store.outputs(document.doc_id):
        return
    result = await render_leased(store, lease, document, force=force)
    decision.written.extend(result.written)
    decision.kept.extend(result.kept)
    decision.stale.extend(result.stale)
    decision.warnings.extend(result.warnings)
    if result.skipped is not None:
        decision.refused.append(Refused(document.name, None, result.skipped))
