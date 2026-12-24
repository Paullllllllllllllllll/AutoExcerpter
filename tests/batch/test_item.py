"""Submitting an item in slices: which pages the store learns about."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

import autoexcerpter.batch.item as item_module
from autoexcerpter.batch.item import BatchItem, BatchItemOutcome
from autoexcerpter.common.images import PagePayload
from autoexcerpter.common.render_workers import RenderWorkers


class Pages:
    """Six pages of four bytes each."""

    source_path = SimpleNamespace(name="doc.pdf")

    def __init__(self) -> None:
        self.built: list[int] = []

    def __len__(self) -> int:
        return 6

    def image_name(self, index: int) -> str:
        return f"page_{index + 1}"

    def build_payload(self, index: int) -> PagePayload:
        self.built.append(index)
        return PagePayload("AAAA", self.image_name(index), index + 1, index, {}, "doc")


def test_pages_rendered_ahead_of_a_refused_slice_stay_as_they_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[int] = []

    async def write(result: Any) -> None:
        written.append(result.idx)

    async def refuse(
        self: BatchItem, requests: Any, plan: Any, outcome: BatchItemOutcome
    ) -> None:
        outcome.status = "failed"

    monkeypatch.setattr(RenderWorkers, "ready", property(lambda self: 4))
    monkeypatch.setattr(item_module, "SLICE_BYTES", 8)
    monkeypatch.setattr(BatchItem, "_submit", refuse)
    item: Any = BatchItem.__new__(BatchItem)
    item.item = SimpleNamespace(kind="pdf")
    item.document = SimpleNamespace(
        transcription=SimpleNamespace(model="m", provider="openai"),
        write_transcription=write,
        key=lambda kind, idx: (kind, idx),
    )
    source: Any = Pages()
    plan: Any = SimpleNamespace(body=lambda request: None)
    outcome: Any = SimpleNamespace(status="submitted")

    requested = asyncio.run(item._transcribe(source, range(6), plan, outcome))

    assert requested == {0, 1}
    assert written == [0, 1, 2]
    assert len(source.built) > len(written)
