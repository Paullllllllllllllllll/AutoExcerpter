"""The Markdown summary of an item."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from autoexcerpter.rendering.bibliography import bibliography_text
from autoexcerpter.rendering.summary import (
    CONSOLIDATED_NOTE,
    PAGE_TYPE_LABELS,
    STRUCTURE_PAGE_TYPE_ORDER,
    IndexedCitation,
    PageRenderData,
    SummaryData,
    citation_details,
    collapse_internal_newlines,
    format_structure_page_range,
    prepare_summary_data,
    sanitize_for_xml,
)


def markdown_summary(
    summary_results: list[dict[str, Any]],
    document_name: str,
    citation_manager: object | None = None,
    data: SummaryData | None = None,
    *,
    generated: datetime,
    transcriptions: list[dict[str, Any]] | None = None,
    citations: Sequence[IndexedCitation] = (),
) -> str:
    """Render the page summaries and references as Markdown.

    The references are the bibliography in *transcriptions*, rows in scan
    order. Where that has none, they are the consolidated *citations*. The
    citation_manager argument is ignored.
    """
    if data is None:
        data = prepare_summary_data(summary_results, None)
    references = bibliography_text(
        transcriptions or [], summary_results, require_anchor=bool(citations)
    )

    lines = [
        *_title_lines(document_name, data, generated),
        *_structure_lines(data.page_type_pages),
        *_page_summary_lines(data.page_render_items),
    ]
    if references:
        lines.extend(["## References", "", references])
    elif citations:
        lines.extend(_consolidated_lines(citations))
    return "\n".join(lines).rstrip("\n") + "\n"


def _title_lines(
    document_name: str, data: SummaryData, generated: datetime
) -> list[str]:
    """Return the H1 title and the italic metadata line."""
    return [
        f"# {sanitize_for_xml(document_name)}",
        "",
        f"*Summary generated {generated.strftime('%Y-%m-%d %H:%M')} "
        f"· {data.content_page_count} content pages "
        f"· {data.source_page_count} total pages*",
        "",
    ]


def _structure_lines(page_type_pages: dict[str, list[tuple[int, str]]]) -> list[str]:
    """Return the Document Structure section, empty when no type has pages."""
    if not any(pages for pages in page_type_pages.values()):
        return []
    lines = ["## Document Structure", ""]
    for pt in STRUCTURE_PAGE_TYPE_ORDER:
        pages = page_type_pages.get(pt, [])
        if pages:
            label = PAGE_TYPE_LABELS.get(pt, pt.replace("_", " ").title())
            page_range = format_structure_page_range(pages)
            lines.append(f"- **{label}**: {page_range}")
    lines.append("")
    return lines


def _page_summary_lines(page_render_items: list[PageRenderData]) -> list[str]:
    """Return the page summaries: one H2 grouping an H3 per page."""
    if not page_render_items:
        return []
    lines = ["## Page Summaries", ""]
    for page_item in page_render_items:
        # Sanitized for the same reason as in the DOCX writer: a page number
        # from a lenient endpoint may carry XML-illegal control characters.
        lines.append(f"### {sanitize_for_xml(page_item.heading_text)}")
        lines.append("")
        for point in page_item.bullet_points:
            sanitized_point = sanitize_for_xml(collapse_internal_newlines(point))
            lines.append(f"- {sanitized_point}")
        lines.append("")
    return lines


def _consolidated_lines(citations: Sequence[IndexedCitation]) -> list[str]:
    """Return the numbered Consolidated References section."""
    lines = ["## Consolidated References", "", f"*{CONSOLIDATED_NOTE}*", ""]
    for number, citation in enumerate(citations, start=1):
        text = sanitize_for_xml(collapse_internal_newlines(citation.text))
        if citation.url:
            label = text.replace("[", "\\[").replace("]", "\\]")
            url = citation.url
            for char in "() <>":
                url = url.replace(char, f"%{ord(char):02X}")
            text = f"[{label}]({url})"
        line = f"{number}. {text}"
        if citation.pages:
            line += f" *({citation.pages})*"
        if details := citation_details(citation):
            line += f" *[{details}]*"
        lines.append(line)
    return lines
