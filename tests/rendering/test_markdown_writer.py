"""The Markdown summary built by rendering/markdown.py.

Covers the title and metadata line, the Document Structure section, the page
summaries (headings, bullets, LaTeX, filtering, order, malformed input), the
transcribed bibliography and the text as a whole (LF newlines, one final
newline). The full layout of a rich document, including the references
block, is pinned by the read-back snapshot in test_readback_snapshots.py.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autoexcerpter.rendering.citations import CitationManager
from autoexcerpter.rendering.markdown import markdown_summary
from autoexcerpter.rendering.summary import prepare_summary_data

GENERATED = datetime(2026, 10, 11, 9, 30, tzinfo=UTC)


def _page(
    number: int | None,
    bullets: list[str],
    number_type: str = "arabic",
    page_types: list[str] | None = None,
    references: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "page_information": {
            "page_number_integer": number,
            "page_number_type": number_type,
            "page_types": page_types or ["content"],
        },
        "bullet_points": bullets,
        "references": references or [],
    }


def _render(tmp_path: Path, results: list[dict[str, Any]], name: str = "Test") -> str:
    return markdown_summary(results, name, generated=GENERATED)


# ============================================================================
# Title and Document Structure
# ============================================================================
class TestMarkdownStructure:
    """Title, metadata line and Document Structure section."""

    def test_h1_without_summary_prefix_and_page_grouping(self, tmp_path: Path) -> None:
        """H1 is the bare document name; pages are grouped under Page Summaries."""
        content = _render(tmp_path, [_page(1, ["Point A"])], "Doc Name")

        assert content.startswith("# Doc Name")
        assert "# Summary of" not in content
        assert "## Page Summaries" in content
        assert "### Page 1" in content
        # No horizontal rule when there are no references.
        assert "\n---\n" not in content

    def test_contains_metadata(self, tmp_path: Path) -> None:
        content = _render(tmp_path, [_page(1, ["Point 1"])])

        assert "*Summary generated 2026-10-11 09:30 " in content
        assert "1 total pages*" in content

    def test_empty_results(self, tmp_path: Path) -> None:
        """No results give the title and a zero page count."""
        content = _render(tmp_path, [], "Empty Doc")

        assert "# Empty Doc" in content
        assert "0 total pages*" in content

    def test_structure_section_for_toc_pages(self, tmp_path: Path) -> None:
        """Table of contents pages appear in the Document Structure section."""
        results = [
            _page(3, [], number_type="roman", page_types=["table_of_contents"]),
            _page(1, ["Some content"]),
        ]

        content = _render(tmp_path, results)

        assert "## Document Structure" in content
        assert "Table of Contents" in content


# ============================================================================
# Page summaries
# ============================================================================
class TestMarkdownSummary:
    """Page headings and bullets of markdown_summary."""

    def test_roman_numeral_pages(self, tmp_path: Path) -> None:
        """A roman page number is written as a lowercase numeral."""
        results = [_page(3, ["Preface content"], number_type="roman")]

        assert "### Page iii" in _render(tmp_path, results)

    def test_appendix_page_heading(self, tmp_path: Path) -> None:
        """Appendix pages get the [Appendix] prefix in their heading."""
        content = _render(
            tmp_path, [_page(100, ["Appendix data"], page_types=["appendix"])]
        )

        assert "### [Appendix] Page 100" in content
        assert "## Page Summaries" in content

    def test_unnumbered_pages(self, tmp_path: Path) -> None:
        """An unnumbered page is headed by its scan position."""
        results = [
            _page(None, ["Unnumbered content"], number_type="none"),
            _page(1, ["Valid content"]),
        ]

        content = _render(tmp_path, results)

        assert "### [No printed number; PDF p. 1]" in content
        assert "### Page 1" in content

    def test_filters_empty_pages(self, tmp_path: Path) -> None:
        results = [_page(1, ["Valid content"]), _page(2, [])]

        content = _render(tmp_path, results)

        assert "### Page 1" in content
        assert "### Page 2" not in content

    def test_total_pages_counts_filtered_pages(self, tmp_path: Path) -> None:
        """The metadata line reports the source page count before filtering."""
        results = [
            _page(1, ["Real content bullet"]),
            _page(2, [], page_types=["blank"]),
        ]
        results[1]["bullet_points"] = None
        data = prepare_summary_data(results, CitationManager())
        assert len(data.filtered_results) == 1
        assert data.source_page_count == 2

        assert "2 total pages*" in _render(tmp_path, results)


class TestMarkdownMalformedInput:
    """Failed pages, non-string bullets, stray newlines and control characters."""

    def test_error_placeholder_is_visible(self, tmp_path: Path) -> None:
        result = _page(3, ["[Error generating summary: request timed out]"])
        result["page_information"]["page_types"] = ["other"]
        result["error"] = "request timed out"

        content = _render(tmp_path, [result])

        assert "[Error generating summary: request timed out]" in content

    def test_only_string_bullets_are_rendered(self, tmp_path: Path) -> None:
        result = _page(1, [])
        result["bullet_points"] = [None, 123, "real bullet"]

        content = _render(tmp_path, [result])

        assert "- real bullet" in content
        assert "123" not in content

    def test_bullet_newline_collapsed(self, tmp_path: Path) -> None:
        content = _render(tmp_path, [_page(1, ["First part\nSecond part"])])

        assert "- First part Second part" in content

    def test_control_character_in_heading_is_removed(self, tmp_path: Path) -> None:
        result = _page(7, ["A bullet"])
        result["page_information"]["page_number_integer"] = "7\x0b"

        content = _render(tmp_path, [result])

        assert "### Page 7" in content
        assert "\x0b" not in content


# ============================================================================
# References
# ============================================================================
class TestMarkdownReferences:
    def test_reference_text_is_copied_without_rewriting(self) -> None:
        text = "3. *A Long\nTitle*.\n\n1. [Reprint]  1920.\n1. [Reprint]  1920."
        pages = [{"transcription": f"## References\n{text}"}]
        content = markdown_summary([], "Doc", generated=GENERATED, transcriptions=pages)

        assert content.endswith(f"## References\n\n{text}\n")

    def test_citations_without_a_transcription_are_never_rendered(self) -> None:
        result = _page(1, ["Body"], references=[{"citation": "From the model."}])
        manager = CitationManager()
        data = prepare_summary_data([result], manager)
        for source, prepared in [(None, None), (manager, data)]:
            content = markdown_summary(
                [result], "Doc", source, prepared, generated=GENERATED
            )
            assert content.endswith("- Body\n")


# ============================================================================
# The text as a whole
# ============================================================================
class TestMarkdownText:
    """Newlines of the .md text."""

    def test_text_ends_with_exactly_one_newline(self, tmp_path: Path) -> None:
        content = _render(tmp_path, [_page(1, ["A bullet"])], "Doc")

        assert content.endswith("- A bullet\n")
        assert not content.endswith("\n\n")

    def test_empty_document_ends_with_one_newline(self, tmp_path: Path) -> None:
        content = _render(tmp_path, [], "Empty Doc")

        assert content.endswith("total pages*\n")
