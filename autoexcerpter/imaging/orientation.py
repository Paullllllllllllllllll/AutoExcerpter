"""Screen a PDF for sideways tables without choosing a turn from ink alone."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from itertools import accumulate
from typing import NamedTuple

import pymupdf
from PIL import Image, ImageOps


class TextLayout(NamedTuple):
    """Describe the visible type in displayed page coordinates."""

    clockwise: int = 0
    baselines: tuple[tuple[float, float], ...] = ()
    mixed: bool = False


class Screen(NamedTuple):
    """Combine the ink axis with the direction of visible type."""

    ratio: float
    text: TextLayout
    aligned: bool

    @property
    def candidate(self) -> bool:
        """Return whether the page needs a direction question."""
        return self.ratio >= 1.1 or (
            bool(self.text.clockwise) and (not self.text.mixed or self.aligned)
        )

    def resolve(self, answer: str | None) -> int | None:
        """Return a confirmed clockwise turn, zero to keep or None for review."""
        if not self.candidate:
            return 0
        choice = (answer or "").strip()
        if choice == "0":
            # A weak suspicion can be cleared, but a strong contradiction cannot.
            return None if self.ratio >= 1.8 or self.aligned else 0
        if choice not in ("90", "270") or self.text.mixed:
            return None
        if self.text.clockwise and self.text.clockwise != int(choice):
            return None
        if self.ratio < 1.1 and not self.aligned:
            return None
        return int(choice)


def text_orientation(page: pymupdf.Page) -> TextLayout:
    """Find visible numeric rows and any competing upright body text."""
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    blocks = page.get_text("dict", flags=flags)["blocks"]
    counts: Counter[int] = Counter()
    rows: dict[int, Counter[int]] = defaultdict(Counter)
    positions: dict[tuple[int, int], tuple[float, float]] = {}
    body = 0
    margins: Counter[bool] = Counter()
    rotation = page.rotation
    matrix = page.rotation_matrix
    width, height = page.rect.width, page.rect.height
    for block in blocks:
        for line in block.get("lines", ()):
            # An invisible text layer can follow the rows of a scan backwards.
            visible = [s for s in line["spans"] if s.get("alpha") and s["text"].strip()]
            if not visible:
                continue
            x, y = line["dir"]
            if max(abs(x), abs(y)) < 0.98:
                continue
            text = " ".join(span["text"] for span in visible)
            length = len("".join(text.split()))
            angle = (0 if x > 0 else 180) if abs(x) > abs(y) else (90 if y < 0 else 270)
            turn = (angle - rotation) % 360
            counts[turn] += length
            span = visible[0]
            origin = pymupdf.Point(span["origin"]) * matrix
            if turn in (90, 270):
                values = re.findall(r"\d+(?:[.,]\d+)*", text)
                if values:
                    # Cells on one baseline can differ by a few PDF points.
                    row = round(origin.x / 4)
                    rows[turn][row] += len(values)
                    positions[turn, row] = (origin.x / width, span["size"] / width)
            elif height * 0.1 < origin.y < height * 0.9:
                body += length
            elif length >= 20:
                margins[origin.y < height / 2] += 1

    best = 90 if counts[90] >= counts[270] else 270
    upright = body >= 40 or counts[0] >= 120 or max(margins.values(), default=0) > 1
    if counts[best] < 20:
        return TextLayout(mixed=upright)
    baselines = tuple(positions[best, row] for row, n in rows[best].items() if n >= 2)
    mixed = upright or counts[360 - best] > 0.1 * counts[best]
    return TextLayout(best, baselines, mixed)


def _aligned(profile: bytes, baseline: float, em: float) -> bool:
    # Digits occupy the band above a baseline. Compare it with the gap below.
    def density(a: float, b: float) -> float | None:
        lo, hi = sorted((round(baseline + a * em), round(baseline + b * em)))
        band = profile[lo:hi] if 0 <= lo < hi <= len(profile) else b""
        return sum(band) / len(band) if band else None

    digits = density(-0.65, -0.05)
    gap = density(0.1, 0.3)
    return digits is not None and gap is not None and digits > max(3, 2 * gap)


def _variation(profile: bytes) -> float:
    # Clip ruling lines. Compare a five-pixel band with its neighborhood
    # to suppress both individual strokes and broad changes in ink density.
    limit = sorted(profile)[int(0.96 * len(profile))]
    values = [min(v, limit) for v in profile]
    sums = list(accumulate(values, initial=0))
    residuals = (
        (sums[i + 20] - sums[i + 15]) / 5 - (sums[i + 35] - sums[i]) / 35
        for i in range(len(values) - 34)
    )
    return math.sqrt(sum(x * x for x in residuals) / (len(values) - 34))


def _ink(image: Image.Image) -> Image.Image:
    gray = ImageOps.autocontrast(image, cutoff=(0, 5))
    return gray.point([255] * 175 + [0] * 81)


def _ink_ratio(ink: Image.Image) -> float:
    w, h = ink.size
    if min(w, h) < 64:
        return 0.0
    body = ink.crop((w // 12, h // 12, w - w // 12, h - h // 12))
    cols = body.resize((body.width, 1), Image.Resampling.BOX).tobytes()
    rows = body.resize((1, body.height), Image.Resampling.BOX).tobytes()
    vertical, horizontal = _variation(cols), _variation(rows)
    return (vertical + 0.1) / (horizontal + 0.1) if vertical >= 1 else 0.0


def screen_orientation(text: TextLayout, image: Image.Image) -> Screen:
    """Compare vertical and horizontal ink bands inside the page margins."""
    scale = min(1.0, 1200 / max(image.size))
    w, h = (round(side * scale) for side in image.size)
    if min(w, h) < 64:
        return Screen(0, text, False)
    small = image.resize((w, h), Image.Resampling.BOX).convert("L")
    ink = _ink(small)
    ratio = _ink_ratio(ink)
    # Regular columns can mask the row signal. Test the actual baselines too.
    aligned = False
    if len(text.baselines) >= 4:
        profile = ink.resize((w, 1), Image.Resampling.BOX).tobytes()
        direction = 1 if text.clockwise == 90 else -1
        matches = sum(
            _aligned(profile, x * w, direction * size * w) for x, size in text.baselines
        )
        aligned = matches >= max(4, 0.75 * len(text.baselines))

    # Veto possible turns on spreads. Weak ink with visible sideways text
    # still needs a direction question and may need a review flag.
    if (ratio >= 1.1 or aligned) and (
        w > h
        or any(
            0 < _ink_ratio(_ink(small.crop((left, 0, right, h)))) < 0.7
            for left, right in ((0, w // 2), (w // 2, w))
        )
    ):
        text = text._replace(mixed=True)
    return Screen(ratio, text, aligned)
