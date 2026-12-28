"""Exercise PDF orientation detection on rendered tables and competing text."""

import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from PIL import Image, ImageChops, ImageDraw

from autoexcerpter.common import images
from autoexcerpter.common.images import PagePayload, PdfPageSource
from autoexcerpter.common.render_workers import RenderWorkers
from autoexcerpter.imaging.orientation import Screen, TextLayout, screen_orientation
from autoexcerpter.imaging.payload import PdfPayloadSource
from autoexcerpter.spec import ImageSpec


def _table(page: pymupdf.Page, turn: int, *, invisible: bool = False) -> None:
    for row in range(14):
        values = "    ".join(str(1000 + row * 17 + col * 63) for col in range(9))
        x = 70 + row * 18
        page.insert_text(
            (x, 530 if turn == 90 else 70),
            values,
            fontsize=11,
            rotate=turn,
            render_mode=3 if invisible else 0,
        )


def _render(
    path: Path, answer: str | None = None
) -> tuple[Image.Image, Image.Image, dict[str, object]]:
    settings = ImageSpec(dpi=144, format="png", grayscale=True)
    with (
        PdfPayloadSource(
            path, images=settings, model_name="gpt-6-astra", check_orientation=True
        ) as source,
        PdfPageSource(path, source.img_cfg, source.model_type) as baseline,
    ):
        screen, question = source.inspect_page(1, direct=True)
        choice = None
        if question and answer:
            choice = next(k for k, v in question.turns.items() if v == int(answer))
        result = source.for_page(screen, question, choice).build_payload(1)
        original = baseline.build_payload(1)
    meta = result.provenance
    assert meta["pdf_page"] == 2
    assert meta["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    if meta["rotation_clockwise"] == 0:
        assert result.base64 == original.base64
    return (
        Image.open(BytesIO(base64.b64decode(result.base64))),
        Image.open(BytesIO(base64.b64decode(original.base64))),
        meta,
    )


@pytest.mark.parametrize(("turn", "rotation"), [(90, 0), (270, 0), (90, 180), (90, 90)])
def test_pdf_table_turn(tmp_path: Path, turn: int, rotation: int) -> None:
    path = tmp_path / "table.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        page = doc.new_page(width=400, height=600)
        _table(page, turn)
        if not rotation:
            page.insert_text((55, 24), "Annual accounts")
        page.set_rotation(rotation)
        doc.save(path)
    expected = (turn - rotation) % 360
    sent, original, meta = _render(path, str(expected))
    assert meta["rotation_clockwise"] == expected
    assert not meta.get("orientation_review")
    target = original.rotate(-expected, expand=True)
    assert sent.size == target.size == (meta["width"], meta["height"])
    assert meta["sent_dpi"] == pytest.approx(144)
    assert ImageChops.difference(sent, target).getbbox() is None


@pytest.mark.parametrize("reason", ["mixed", "scan", "hidden", "conflict", "failure"])
def test_uncertain_pdf_keeps_original(tmp_path: Path, reason: str) -> None:
    path = tmp_path / "uncertain.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        page = doc.new_page(width=400, height=600)
        _table(page, 90)
        if reason == "mixed":
            page.insert_text((50, 550), "This upright paragraph discusses the table.")
            page.insert_text((50, 565), "It must stay in the original orientation.")
        if reason in ("scan", "hidden", "conflict"):
            scan = page.get_pixmap().tobytes()
            if reason != "conflict":
                doc.delete_page(1)
                page = doc.new_page(width=400, height=600)
                page.insert_image(page.rect, stream=scan)
                if reason == "hidden":
                    _table(page, 90, invisible=True)
            else:
                page.insert_image(
                    page.rect, stream=scan, rotate=90, keep_proportion=False
                )
        doc.save(path)
    if reason == "failure":
        with patch.object(pymupdf.Page, "get_text", side_effect=ValueError("bad text")):
            _, _, meta = _render(path)
    else:
        _, _, meta = _render(path, "90" if reason in ("mixed", "conflict") else None)
    assert meta["rotation_clockwise"] == 0
    assert meta["orientation_review"] is True


@pytest.mark.parametrize("answer", [None, "0", "180", "90 degrees", "UNSURE", "270"])
def test_unconfirmed_turn(answer: str | None) -> None:
    assert Screen(2, TextLayout(90), True).resolve(answer) is None


def test_ink_can_confirm_an_axis_but_never_a_sign() -> None:
    assert Screen(0.5, TextLayout(90), False).resolve("90") is None
    assert Screen(1.2, TextLayout(), False).resolve("0") == 0
    assert Screen(2, TextLayout(), False).resolve(None) is None
    assert Screen(2, TextLayout(), False).resolve(" 270 ") == 270


def test_ink_only_screen() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=600)
        for i in range(20):
            page.insert_text(
                (50, 60 + i * 22), "A row of figures    123   456   789   012"
            )
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), colorspace=pymupdf.csGRAY)
        image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    assert not screen_orientation(TextLayout(), image).candidate
    rotated = screen_orientation(TextLayout(), image.rotate(90, expand=True))
    assert rotated.candidate
    assert rotated.text.mixed
    assert rotated.resolve("90") is None  # Landscape pages may be spreads.


@pytest.mark.parametrize("left", [True, False])
def test_upright_half_vetoes_a_turn(left: bool) -> None:
    image = Image.new("L", (800, 1200), 255)
    draw = ImageDraw.Draw(image)
    prose, table = (0, 400) if left else (400, 0)
    for y in range(100, 1100, 25):
        draw.rectangle((prose + 45, y, prose + 350 - y % 37, y + 3), fill=0)
    for x in range(40, 350, 16):
        draw.rectangle((table + x, 90, table + x + 7, 1110), fill=0)
    screen = screen_orientation(TextLayout(90), image)
    assert screen.ratio >= 1.1
    assert screen.text.mixed and screen.resolve("90") is None


def test_weak_table_with_a_horizontal_half_still_gets_reviewed() -> None:
    image = Image.new("L", (780, 1200), 255)
    draw = ImageDraw.Draw(image)
    for x in range(90, 340, 20):
        draw.rectangle((x, 160, x + 1, 1000), fill=0)
    for y in range(130, 1000, 25):
        draw.rectangle((445, y, 700 - y % 27, y + 4), fill=0)
    # One visible numeric baseline gives the direction but cannot confirm it.
    screen = screen_orientation(TextLayout(90, ((0.35, 0.025),)), image)
    assert 0 < screen.ratio < 1.1 and not screen.aligned
    assert screen.candidate
    assert screen.resolve("90") is None


def test_competing_text_needs_ink_evidence_to_trigger_a_question() -> None:
    stamp = TextLayout(90, mixed=True)
    assert not Screen(1, stamp, False).candidate
    assert Screen(1, stamp, True).candidate
    assert Screen(1.1, stamp, False).candidate
    assert Screen(1, TextLayout(90), False).candidate


@pytest.mark.parametrize(
    ("provider", "model"),
    [("google", "gemini-3-flash"), ("custom", "vision"), ("openai", "gpt-5-mini")],
)
def test_turn_preserves_box_fit_resolution(
    tmp_path: Path, provider: str, model: str
) -> None:
    path = tmp_path / "table.pdf"
    with pymupdf.open() as doc:
        _table(doc.new_page(width=400, height=600), 90)
        doc.save(path)
    settings = ImageSpec(dpi=144, format="png", grayscale=True)
    with PdfPayloadSource(
        path, provider, model, settings, check_orientation=True
    ) as source:
        screen, question = source.inspect_page(0, direct=True)
        assert question is not None
        answer = next(k for k, v in question.turns.items() if v == 90)
        sent = source.for_page(screen, question, answer).build_payload(0)
        original = source.build_payload(0)
    before = Image.open(BytesIO(base64.b64decode(original.base64)))
    after = Image.open(BytesIO(base64.b64decode(sent.base64)))
    assert after.size == before.size[::-1]
    assert (
        ImageChops.difference(after, before.rotate(-90, expand=True)).getbbox() is None
    )


def test_parallel_helper_keeps_each_pages_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "parallel.pdf"
    turns = [90, 90, 90, 0, 270, 0, 90, 270]
    with pymupdf.open() as doc:
        for i, turn in enumerate(turns):
            page = doc.new_page(width=400, height=600)
            if turn:
                _table(page, turn)
            page.insert_text((55, 24), f"Annual accounts {i}")
        doc.save(path)
    workers = RenderWorkers(limit=0)
    monkeypatch.setattr(images, "RENDER_WORKERS", workers)
    with (
        PdfPayloadSource(
            path,
            model_name="gpt-6-astra",
            images=ImageSpec(dpi=96),
            check_orientation=True,
        ) as source,
        closing(workers),
    ):
        settings = source.settings_provenance()
        pages = []
        for i, turn in enumerate(turns):
            screen, question = source.inspect_page(i, direct=True)
            answer = (
                next(k for k, v in question.turns.items() if v == turn)
                if question
                else None
            )
            pages.append(source.for_page(screen, question, answer))

        def render(index: int) -> PagePayload:
            return pages[index].build_payload(index)

        expected = [render(i) for i in range(len(turns))]
        assert [p.provenance["rotation_clockwise"] for p in expected] == turns
        assert (
            len({p.provenance["orientation_question_sha256"] for p in expected[:3]})
            == 3
        )
        workers._started = True
        workers._start()
        assert workers.ready == 1
        with (
            patch.object(
                PdfPayloadSource, "_build", side_effect=AssertionError("local fallback")
            ),
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            # First force reuse for equal angles with different records.
            actual = list(pool.map(render, range(3)))
            actual.extend(pool.map(render, range(3, len(turns))))
        assert actual == expected
        assert source.settings_provenance() == settings
        assert all(page.settings_provenance() == settings for page in pages)


def test_hidden_text_cannot_reverse_a_scan(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=600)
        _table(page, 90)
        scan = page.get_pixmap().tobytes()
        page = doc.new_page(width=400, height=600)
        page.insert_image(page.rect, stream=scan)
        _table(page, 270, invisible=True)
        doc.save(path)
    _, _, meta = _render(path, "90")
    assert meta["rotation_clockwise"] == 90
    with pymupdf.open(path) as doc:
        doc[1].set_rotation(90)
        upright = tmp_path / "upright.pdf"
        doc.save(upright)
    _, _, meta = _render(upright)
    assert meta["rotation_clockwise"] == 0
    assert "orientation_review" not in meta
