"""Exercise the PDF check through offline provider calls and the page store."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pymupdf
import pytest

from autoexcerpter.common.images import PdfPageSource
from autoexcerpter.common.retry import RunStopped
from autoexcerpter.common.sqlite import read_rows
from autoexcerpter.imaging.payload import PdfPayloadSource
from autoexcerpter.imaging.question import Question
from autoexcerpter.output.store import DATABASE_NAME
from autoexcerpter.pipeline.item import ItemProcessor, open_source
from autoexcerpter.pipeline.orientation import ask_orientation
from autoexcerpter.pipeline.types import ItemSpec
from autoexcerpter.settings import Endpoint, Settings, SettingsError
from tests.imaging.test_orientation import _table
from tests.llm import helpers
from tests.pipeline.helpers import make_job, make_progress, make_runner, stored_document


@pytest.fixture
def sideways(tmp_path: Path) -> Path:
    path = tmp_path / "table.pdf"
    with pymupdf.open() as doc:
        _table(doc.new_page(width=400, height=600), 90)
        doc.save(path)
    return path


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "gpt-6-luna"),
        ("google", "gemini-3-flash"),
        ("anthropic", "claude-sonnet-5-5"),
        ("openrouter", "openai/gpt-5.4-mini"),
        ("custom", "vision"),
    ],
)
async def test_orientation_request(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str
) -> None:
    script = helpers.install(monkeypatch, [" A ", "A or B"])
    endpoint = Endpoint("local", "https://example.invalid", "TEST_API_KEY")
    env = helpers.env(endpoints={"local": endpoint})
    phase = helpers.phase(
        model,
        provider,
        endpoint="local" if provider == "custom" else None,
        options={"reasoning": {"effort": "xhigh"}},
    )
    question = Question(b"test", "Which panel?", {"A": 90, "B": 270, "C": 0})
    assert await ask_orientation(env, phase, question) == "A"
    assert await ask_orientation(env, phase, question) == "invalid"
    first, _ = script.requests
    assert "Which panel?" in str(first.messages) and "dGVzdA==" in str(first.messages)
    assert "xhigh" not in str(first.kwargs)
    if provider == "openai":
        assert "original" in str(first.messages)
        assert first.kwargs["reasoning"] == {"effort": "none"}
    assert env.usage.roles == ("orientation",)
    assert env.usage.total().total_tokens == 240


def test_batch_only_flags_candidates(sideways: Path) -> None:
    assert not Settings().images.check_orientation
    with pytest.raises(SettingsError):
        Settings.from_mapping({"images": {"check_orientation": "yes"}})
    item = ItemSpec(kind="pdf", path=sideways)
    enabled = Settings.from_mapping({"images": {"check_orientation": True}})
    with (
        open_source(
            item, make_job(check_orientation=enabled.images.check_orientation)
        ) as batch,
        open_source(item, make_job()) as off,
    ):
        flagged = batch.build_payload(0)
        original = off.build_payload(0)
        assert batch.img_cfg == off.img_cfg
        assert flagged.base64 == original.base64
        assert flagged.provenance["orientation_review"] is True
        assert flagged.provenance["orientation_answer"] is None
        assert flagged.provenance["source_sha256"]
        assert "orientation_review" not in original.provenance


def test_off_skips_hash_and_preserves_original_record(sideways: Path) -> None:
    with (
        patch("autoexcerpter.imaging.payload.sha256_of_file") as digest,
        PdfPayloadSource(sideways) as off,
        PdfPageSource(sideways, off.img_cfg, off.model_type) as baseline,
    ):
        assert off.build_payload(0) == baseline.build_payload(0)
        digest.assert_not_called()


async def test_failed_question_and_stop(sideways: Path, tmp_path: Path) -> None:
    runner = make_runner(tmp_path)
    with PdfPayloadSource(sideways, check_orientation=True) as source:
        runner.orientation = AsyncMock(side_effect=ValueError("failed"))
        payload = await runner._render(source, 0)
        assert payload.provenance["orientation_review"]
        assert payload.base64 == source.build_payload(0).base64
        runner.orientation = AsyncMock(side_effect=RunStopped("stop"))
        async with stored_document(tmp_path) as document:
            runner.document = document
            with pytest.raises(RunStopped):
                await runner.run(0, source, make_progress())


async def test_unstored_question_prevents_transcription(
    tmp_path: Path, sideways: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = helpers.env()
    script = helpers.install(monkeypatch, ["UNSURE", helpers.TRANSCRIPTION_ANSWER])
    out = tmp_path / "out"
    async with stored_document(out) as document:
        processor = ItemProcessor(
            ItemSpec(kind="pdf", path=sideways),
            out,
            make_job(check_orientation=True),
            document,
            env=env,
        )
        failure = ValueError("cannot store attempt")
        with patch.object(document.store, "append_response", side_effect=failure):
            assert not await processor.process()
        assert processor.runner.write_errors == [failure]
        assert document.units()[0].status == "pending"
    assert len(script.requests) == 1
    assert env.usage.roles == ("orientation",)


async def test_clear_upright_or_disabled_never_asks(
    sideways: Path, tmp_path: Path
) -> None:
    upright = tmp_path / "upright.pdf"
    with pymupdf.open(sideways) as doc:
        doc[0].set_rotation(90)
        doc.save(upright)
    runner = make_runner(tmp_path)
    question = AsyncMock()
    runner.orientation = question
    for path, enabled in ((upright, True), (sideways, False)):
        with PdfPayloadSource(path, check_orientation=enabled) as source:
            result = await runner._render(source, 0)
            assert result.base64 == source.build_payload(0).base64
            assert "orientation_review" not in result.provenance
    question.assert_not_awaited()


async def test_page_counts_question_once_and_keeps_transcription_response(
    tmp_path: Path, sideways: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with PdfPayloadSource(sideways) as source:
        _, question = source.inspect_page(0, direct=True)
    assert question is not None
    answer = next(k for k, v in question.turns.items() if v == 90)
    retry = helpers.rules("transcription", no_transcribable_text=(True, 1, 0.0, 1.0))
    env = helpers.env(retry=retry)
    blank = {**helpers.TRANSCRIPTION_ANSWER, "no_transcribable_text": True}
    script = helpers.install(monkeypatch, [answer, blank, helpers.TRANSCRIPTION_ANSWER])
    out = tmp_path / "out"
    async with stored_document(out) as document:
        processor = ItemProcessor(
            ItemSpec(kind="pdf", path=sideways),
            out,
            make_job(check_orientation=True),
            document,
            env=env,
        )
        assert await processor.process()
        (unit,) = document.units()
        assert unit.usage["total_tokens"] == env.usage.total().total_tokens == 360
        assert env.usage.get("orientation").total_tokens == 120
        assert unit.provenance["image_provenance"]["rotation_clockwise"] == 90
    assert len(script.requests) == 3
    first, _, last = read_rows(out / DATABASE_NAME, "responses")
    assert first["role"] == "orientation"
    assert last["role"] == "transcription"
    assert unit.response_id == last["response_id"]
