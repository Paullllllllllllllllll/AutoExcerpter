"""Payload sources of one input item, on the shared page sources.

``PdfPayloadSource`` and ``FolderPayloadSource`` resolve the image settings of
the transcription model and hand them to ``common.images``. Both expose
``__len__``, ``image_name(index)``, ``build_payload(index)``,
``file_provenance()`` and ``close()``.
"""

from __future__ import annotations

import hashlib
import logging
from copy import copy
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from autoexcerpter.common.images import (
    IMAGE_EXTENSIONS,
    FolderPageSource,
    PagePayload,
    PdfPageSource,
    _PageIdentity,
    list_folder_images,
    sha256_of_file,
)
from autoexcerpter.imaging.orientation import (
    Screen,
    screen_orientation,
    text_orientation,
)
from autoexcerpter.imaging.question import Question, make_question, thumbnail
from autoexcerpter.imaging.settings import resolve_image_settings
from autoexcerpter.spec import ImageSpec

logger = logging.getLogger(__name__)


def get_image_paths_from_folder(folder_path: Path) -> list[Path]:
    """Return the supported images of *folder_path* in natural filename order."""
    logger.info(f"Scanning image folder: {folder_path.name}...")
    image_paths = list_folder_images(folder_path, IMAGE_EXTENSIONS)
    logger.info(f"Found {len(image_paths)} images in folder.")
    return image_paths


class PdfPayloadSource(PdfPageSource):
    """Render the pages of one PDF for a transcription model."""

    def __init__(
        self,
        pdf_path: Path,
        provider: str | None = "openai",
        model_name: str | None = "",
        images: ImageSpec | None = None,
        original_max_side_px: int | None = None,
        *,
        check_orientation: bool = False,
    ) -> None:
        img_cfg, model_type, section = resolve_image_settings(
            provider, model_name, images, original_max_side_px
        )
        self._source_sha256 = sha256_of_file(pdf_path) if check_orientation else None
        self.check_orientation = check_orientation
        self._decision: dict[str, Any] | None = None
        super().__init__(pdf_path, img_cfg, model_type, section=section)

    def inspect_page(
        self, index: int, *, direct: bool
    ) -> tuple[Screen | None, Question | None]:
        """Screen the displayed PDF page and prepare a question only for direct runs."""
        try:
            with self._render_lock:
                if self._doc is None:
                    raise RuntimeError("PDF page source is closed")
                page = self._doc[index]
                text = text_orientation(page)
                small = thumbnail(page)
            screen = screen_orientation(text, small)
            return screen, make_question(small) if direct and screen.candidate else None
        except (
            RuntimeError,
            ValueError,
            OSError,
            ArithmeticError,
            KeyError,
            TypeError,
            pymupdf.mupdf.FzErrorBase,
        ) as exc:
            logger.warning("Cannot check orientation on page %s: %s", index + 1, exc)
            return None, None

    @staticmethod
    def _resolve(
        screen: Screen | None, question: Question | None, answer: str | None
    ) -> dict[str, Any]:
        suggested = question.turns.get(answer or "") if question else None
        choice = str(suggested) if suggested is not None else None
        turn = screen.resolve(choice) if screen else None
        info: dict[str, Any] = {
            "orientation_policy": 1,
            "orientation_screen": None
            if screen is None
            else {
                "candidate": screen.candidate,
                "ink_ratio": round(screen.ratio, 4),
                "text_clockwise": screen.text.clockwise,
                "aligned": screen.aligned,
                "competing_text": screen.text.mixed,
            },
            "orientation_answer": answer,
            "orientation_suggested_clockwise": suggested,
            "rotation_clockwise": turn or 0,
        }
        if question:
            info["orientation_question_sha256"] = hashlib.sha256(
                question.jpeg
            ).hexdigest()
        if turn is None:
            info["orientation_review"] = True
        return info

    def for_page(
        self, screen: Screen | None, question: Question | None, answer: str | None
    ) -> PdfPayloadSource:
        """Give a single render its decision without changing the shared source."""
        source = copy(self)
        source._doc = self._doc
        source._decision = self._resolve(screen, question, answer)
        return source

    def build_payload(self, index: int) -> PagePayload:
        """Attach this page's record after the renderer returns its image."""
        if not self.check_orientation:
            return super().build_payload(index)
        decision = self._decision
        if decision is None:
            # Batch submission never calls a model outside its batch.
            screen, _ = self.inspect_page(index, direct=False)
            decision = self._resolve(screen, None, None)

        # A helper reuses a PDF while its path and image settings match.
        # Only the angle affects rendering. Keep the record in this process
        # and the temporary key out of the document's settings fingerprint.
        render = copy(self)
        render._doc = self._doc
        render.check_orientation = False
        render._decision = None
        render.img_cfg = {
            **self.img_cfg,
            "_orientation": decision["rotation_clockwise"],
        }
        payload = PdfPageSource.build_payload(render, index)
        payload.provenance.update(
            source_sha256=self._source_sha256, pdf_page=index + 1, **decision
        )
        return payload

    def _encode(
        self,
        image: Image.Image,
        page: _PageIdentity,
        provenance: dict[str, Any],
        img_cfg: dict[str, Any],
        *,
        effective_dpi: float | None = None,
    ) -> PagePayload:
        orientation = img_cfg.get("_orientation")
        if orientation:
            image = image.rotate(-orientation, expand=True)
            img_cfg = {
                **img_cfg,
                "_target_size": img_cfg["_target_size"][::-1],
                "high_target_box": img_cfg["high_target_box"][::-1],
            }
            # The encoder computes sent DPI along the width of the turned raster.
            for x, y in (
                ("source_width", "source_height"),
                ("source_dpi_x", "source_dpi_y"),
            ):
                provenance[x], provenance[y] = provenance[y], provenance[x]
        return super()._encode(
            image, page, provenance, img_cfg, effective_dpi=effective_dpi
        )


class FolderPayloadSource(FolderPageSource):
    """Load the images of one folder for a transcription model."""

    def __init__(
        self,
        folder_path: Path,
        provider: str | None = "openai",
        model_name: str | None = "",
        images: ImageSpec | None = None,
        original_max_side_px: int | None = None,
    ) -> None:
        img_cfg, model_type, section = resolve_image_settings(
            provider, model_name, images, original_max_side_px
        )
        super().__init__(
            folder_path,
            img_cfg,
            model_type,
            image_paths=get_image_paths_from_folder(folder_path),
            section=section,
        )


__all__ = [
    "FolderPayloadSource",
    "PdfPayloadSource",
    "get_image_paths_from_folder",
]
