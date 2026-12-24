"""Which files are items; whole folders are covered by test_discovery_rules.py."""

from __future__ import annotations

from pathlib import Path

from autoexcerpter.pipeline.scanner import (
    _build_image_folder_items,
    is_pdf_file,
    is_supported_image,
)

IMAGES = (".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".gif", ".webp")


def test_the_extension_makes_a_pdf_in_any_case() -> None:
    for name in ("document.pdf", "DOCUMENT.PDF", "file.Pdf"):
        assert is_pdf_file(Path(name)) is True, name
    for name in ("photo.jpg", "document", "pdf_backup.zip", ".hidden"):
        assert is_pdf_file(Path(name)) is False, name


def test_the_extension_makes_an_image_in_any_case() -> None:
    for extension in IMAGES:
        assert is_supported_image(Path(f"image{extension}")) is True, extension
        assert is_supported_image(Path(f"image{extension.upper()}")) is True, extension
    for extension in (".pdf", ".txt", ".doc", ".svg", ".ico", ".psd", ".raw", ""):
        assert is_supported_image(Path(f"file{extension}")) is False, extension


def test_a_folder_without_images_is_no_item(tmp_path: Path) -> None:
    assert _build_image_folder_items({tmp_path: []}) == []
