"""Prepare the original page for the orientation screen."""

from __future__ import annotations

import hashlib
from io import BytesIO
from itertools import permutations
from typing import NamedTuple

import pymupdf
from PIL import Image, ImageDraw, ImageFont


class Question(NamedTuple):
    """One image, a plain text question and its valid clockwise turns."""

    jpeg: bytes
    prompt: str
    turns: dict[str, int]


def thumbnail(page: pymupdf.Page) -> Image.Image:
    """Render the displayed page in grayscale with a 1,200 pixel long side."""
    scale = 1199.99 / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY
    )
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def make_question(image: Image.Image) -> Question:
    """Encode the thumbnail and request a reading direction."""
    digest = hashlib.sha256(image.tobytes()).digest()
    order = list(permutations((0, 90, 270)))[int.from_bytes(digest[:4]) % 6]
    answers = dict(zip("ABC", order, strict=True))
    prompt = "In which panel can the main table be read upright? A, B, C or UNSURE"
    panel = image.copy()
    panel.thumbnail((720, 720), Image.Resampling.LANCZOS)
    board = Image.new("L", (3 * 736, 784), 255)
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=38)
    for i, (label, turn) in enumerate(answers.items()):
        center = 368 + i * 736
        draw.text((center, 24), label, fill=0, font=font, anchor="mm")
        pic = panel.rotate(-turn, expand=True)
        board.paste(pic, (center - pic.width // 2, 416 - pic.height // 2))
        if i:
            draw.line((i * 736, 0, i * 736, 783), fill=120, width=2)
    image = board
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return Question(buf.getvalue(), prompt, answers)
