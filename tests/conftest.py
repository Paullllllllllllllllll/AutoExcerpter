"""Fixtures and builders of the AutoExcerpter tests.

``tests/common/harness.py`` isolates the session and every test; the autouse
``_hermetic`` fixture installs it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
from collections.abc import Callable, Generator, Iterator, Mapping
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pymupdf
import pytest

from autoexcerpter.common.testing import WriteGuard
from autoexcerpter.settings import Settings
from autoexcerpter.spec import RunSpec, resolve_spec
from tests.common.harness import Harness, commit_without_the_disk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARNESS = Harness("autoexcerpter", secret_prefixes=("OPENALEX_",))


__all__ = [
    "HARNESS",
    "PROJECT_ROOT",
    "WriteGuard",
    "image_config",
    "make_settings",
    "make_spec",
]


# ============================================================================
# Per-test isolation (autouse)
# ============================================================================
@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    """Isolate the session from the machine it runs on."""
    HARNESS.configure(config)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore the environment changed in ``pytest_configure``."""
    HARNESS.unconfigure()


@pytest.fixture(autouse=True)
def _hermetic(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[WriteGuard]:
    """Isolate the test and fail it when it writes outside the temp folder."""
    with HARNESS.isolate(
        tmp_path, tmp_path_factory.getbasetemp(), monkeypatch
    ) as guard:
        yield guard


@pytest.fixture
def write_guard(_hermetic: WriteGuard) -> WriteGuard:
    """Return the write guard so a test can consume expected violations."""
    return _hermetic


@pytest.fixture(autouse=True)
def _fast_commits(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skip the disk in commits; ``tests/common`` tests the real settings."""
    if "common" not in request.path.parts:
        commit_without_the_disk(monkeypatch)


# ============================================================================
# Path Fixtures
# ============================================================================
@pytest.fixture
def temp_dir(tmp_path: Path) -> Generator[Path]:
    """Return a directory under ``tmp_path`` for test outputs."""
    out_dir = tmp_path / "temp_dir"
    out_dir.mkdir()
    yield out_dir


# ============================================================================
# PDF Fixtures
# ============================================================================
@pytest.fixture
def make_pdf(tmp_path: Path) -> Callable[..., Path]:
    """Return a factory that writes a tiny PDF with the given page count."""

    def _make(name: str = "doc.pdf", num_pages: int = 1) -> Path:
        pdf_path = tmp_path / name
        doc = pymupdf.open()
        for i in range(num_pages):
            page = doc.new_page(width=200, height=300)
            page.insert_text((50, 100), f"Page {i + 1}")
        doc.save(pdf_path)
        doc.close()
        return pdf_path

    return _make


# ============================================================================
# Settings and spec builders
# ============================================================================
def make_spec(input_path: Path | str = "doc.pdf", **flags: Any) -> RunSpec:
    """Return a run spec from option values keyed by option name."""
    return resolve_spec({"input": Path(input_path), **flags}).spec


def make_settings(**changes: Any) -> Settings:
    """Return the code-default settings with *changes* applied."""
    return dataclasses.replace(Settings(), **changes)


@pytest.fixture
def mock_image_processing_config() -> dict[str, Any]:
    """Return small image sections at 300 DPI with a high detail profile."""
    return {
        "api_image_processing": {
            "target_dpi": 300,
            "jpeg_quality": 95,
            "grayscale_conversion": True,
            "handle_transparency": True,
            "llm_detail": "high",
            "low_max_side_px": 512,
            "high_target_box": [768, 1536],
        },
        "google_image_processing": {
            "target_dpi": 300,
            "jpeg_quality": 95,
            "grayscale_conversion": True,
            "handle_transparency": True,
            "media_resolution": "high",
            "low_max_side_px": 512,
            "high_target_box": [768, 768],
        },
        "anthropic_image_processing": {
            "target_dpi": 300,
            "jpeg_quality": 95,
            "grayscale_conversion": True,
            "handle_transparency": True,
            "resize_profile": "auto",
            "low_max_side_px": 512,
            "high_max_side_px": 1568,
        },
    }


@contextlib.contextmanager
def image_config(
    sections: Mapping[str, Any], image_size: str | None = None
) -> Iterator[None]:
    """Use *sections* as the image settings while the context is open.

    *image_size* is the OpenAI image detail option of the transcription
    model; None sends no detail.
    """
    import autoexcerpter.imaging.settings as image_settings

    def detail_option(provider: str | None, images: Any = None) -> str | None:
        return image_size

    with (
        patch.object(image_settings, "IMAGE_PROCESSING", sections),
        patch.object(image_settings, "request_detail_option", detail_option),
    ):
        yield


@pytest.fixture
def mock_image_processing(
    mock_image_processing_config: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Install the small image sections (no image detail) for one test."""
    with image_config(mock_image_processing_config):
        yield mock_image_processing_config


# ============================================================================
# Citation Fixtures
# ============================================================================
@pytest.fixture
def sample_citations() -> list[str]:
    """Return sample citation strings for testing."""
    return [
        "Smith, J. (2020). Introduction to Testing. New York: Test Press.",
        "Johnson, A., & Williams, B. (2019). Advanced Python Testing. "
        "London: Code Publishers.",
        "Brown, C. (2021). Modern Software Development. Cambridge University Press.",
        "Smith, J. (2020). Introduction to Testing. New York: Test Press.",  # Duplicate
    ]


@pytest.fixture
def mock_openalex_response() -> dict[str, Any]:
    """Return a mock OpenAlex API response."""
    return {
        "id": "https://openalex.org/W12345",
        "doi": "https://doi.org/10.1234/test.2020.001",
        "title": "Introduction to Testing",
        "publication_year": 2020,
        "authorships": [
            {"author": {"display_name": "John Smith"}},
        ],
        "primary_location": {
            "source": {"display_name": "Test Press"},
        },
    }


# ============================================================================
# Environment Fixtures
# ============================================================================
@pytest.fixture
def mock_api_keys() -> Generator[None]:
    """Stub the provider API key variables with test values."""
    with patch.dict(
        os.environ,
        {
            "OPENAI_API_KEY": "test-openai-key",
            "ANTHROPIC_API_KEY": "test-anthropic-key",
            "GOOGLE_API_KEY": "test-google-key",
            "OPENROUTER_API_KEY": "test-openrouter-key",
        },
    ):
        yield
