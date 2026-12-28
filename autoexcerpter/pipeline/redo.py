"""Make single pages of a stored item again, as candidates beside the stored ones.

:class:`RedoProcessor` runs the item processor's page runner on the pages a
``run --redo`` names. Its document handle writes no unit, summary, citation or
file: each page that succeeds becomes one row of ``page_candidates``
(:mod:`autoexcerpter.output.candidates`), written once its summary is made, so
an interrupted run keeps the finished candidates. A page that fails gets no
candidate; the provider's responses to it stay in the store like all others.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autoexcerpter.common.retry import RunStopped
from autoexcerpter.common.store import UnitResult
from autoexcerpter.output.candidates import (
    REDO_PAGE,
    CandidateDraft,
    write_candidate,
)
from autoexcerpter.output.store import (
    KIND_TRANSCRIPTION,
    SummaryRow,
    image_settings_record,
)
from autoexcerpter.pipeline.item import ItemProcessor, PayloadSource
from autoexcerpter.pipeline.job import ItemJob
from autoexcerpter.pipeline.types import ItemSpec
from autoexcerpter.pipeline.units import DocumentHandle

__all__ = ["CandidateHandle", "RedoProcessor"]


@dataclass(frozen=True)
class CandidateHandle(DocumentHandle):
    """A document handle that turns a page's results into a candidate.

    *kind* is what the run makes again and *input_sha256* the hash of the
    input it reads. *made* and *failed* collect the pages by index.
    """

    kind: str = REDO_PAGE
    input_sha256: str = ""
    images: dict[str, Any] = field(default_factory=dict)
    made: list[int] = field(default_factory=list)
    failed: dict[int, str] = field(default_factory=dict)
    _read: dict[int, UnitResult] = field(default_factory=dict)

    async def write_transcription(self, result: UnitResult) -> None:
        """Hold a new reading until its summary is made."""
        self._read[result.idx] = result

    async def write_summary(self, result: UnitResult, row: SummaryRow | None) -> None:
        """Store the page's candidate, unless its reading or summary failed.

        Raises:
            LeaseLostError: The lease expired or passed to another holder.
            sqlite3.Error: The write failed.
        """
        reading = self._read.pop(result.idx, None)
        for part in (reading, result):
            if part is not None and part.status == "failed":
                self.failed[result.idx] = part.error or "failed"
                return
        if row is None:
            self.failed[result.idx] = "no summary"
            return
        await write_candidate(
            self.store,
            self.lease,
            CandidateDraft(
                kind=self.kind,
                input_sha256=self.input_sha256,
                summary=result,
                row=row,
                transcription=reading,
                image_settings=self.images if reading is not None else None,
            ),
        )
        self.made.append(result.idx)


class RedoProcessor(ItemProcessor):
    """Make the candidates of an item's *pages*; its stored pages stay valid.

    After :meth:`process`, ``last_run_report`` holds the page counts and the
    handle the pages made and failed. No file is written.
    """

    def __init__(
        self,
        item: ItemSpec,
        output_dir: Path,
        job: ItemJob,
        document: CandidateHandle,
        *,
        pages: Sequence[int],
        **run: Any,
    ) -> None:
        super().__init__(item, output_dir, job, document, **run)
        self.candidates = document
        self.pages = list(pages)

    @property
    def selected(self) -> list[int]:
        """The pages of the item this run works, in source order."""
        return self.pages

    @property
    def made(self) -> tuple[int, ...]:
        """The 1-based pages of which a candidate was stored."""
        return tuple(sorted(idx + 1 for idx in self.candidates.made))

    async def _run(self, source: PayloadSource) -> bool:
        """Make a candidate of every page; a stopped run keeps those made."""
        handle = self.candidates
        self.page_count = len(source)
        self.ticket.expect(len(self.pages))
        await self._store_artifacts()
        try:
            if handle.kind == REDO_PAGE:
                handle.images.update(_images(source))
                await self._transcribe_pending(source, self.pages)
            else:
                stored = {unit.idx: unit for unit in handle.units(KIND_TRANSCRIPTION)}
                await self._summarize_stored(stored, self.pages)
        except RunStopped:
            self.units_left = len(self.pages) - len(handle.made) - len(handle.failed)
            raise
        finally:
            self._report()
        if self.runner.lost is not None:
            raise self.runner.lost
        for idx, error in sorted(handle.failed.items()):
            self.events.warning(
                f"'{self.name}': page {idx + 1} got no candidate: {error}"
            )
        return len(handle.made) == len(self.pages)

    def _report(self) -> None:
        made, failed = len(self.candidates.made), len(self.candidates.failed)
        self.last_run_report = {
            "pages_total": self.page_count,
            "pages_attempted": made + failed,
            "pages_ok": made,
            "pages_failed": failed,
            "pages_deferred": len(self.pages) - made - failed,
            "summary_failures": 0,
            "elapsed_s": time.time() - self.started_at,
            "avg_api_s": None,
            "outputs": [],
        }


def _images(source: PayloadSource) -> Mapping[str, Any]:
    return image_settings_record(source.img_cfg)
