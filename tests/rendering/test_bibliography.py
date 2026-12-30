"""Selection of reference sections from stored transcription pages."""

from __future__ import annotations

from typing import Any

import pytest

from autoexcerpter.rendering.bibliography import bibliography_text


def _page(index: int, text: str, **extra: Any) -> dict[str, Any]:
    return {"original_input_order_index": index, "transcription": text, **extra}


def _summary(index: int, *types: str, **extra: Any) -> dict[str, Any]:
    return {
        "original_input_order_index": index,
        "page_information": {"page_types": list(types)},
        **extra,
    }


@pytest.mark.parametrize(
    "heading",
    [
        "## Bibliography",
        "**Works Cited**",
        "3.2 RÉFÉRENCES",
        "Literaturverzeichnis:",
        "# Quellen- und Literaturverzeichnis",
        "Bibliografía",
        "Literature cited",
    ],
)
def test_heading_and_next_section_bound_the_list(heading: str) -> None:
    body = "[4] Weiss, *A\n  title*. 1913.\n\n[4] Weiss, *A\n  title*. 1913."
    text = f"Conclusion\nThe last claim.\n{heading}\n\n{body}\nAppendix A\nTable"
    assert bibliography_text([_page(4, text)], []) == body


def test_join_by_scan_across_a_mixed_start_and_end() -> None:
    pages = [
        _page(3, "Claim.[^2]\n## References\nA. *Wrapped\n[^2]: A note\ncontinued."),
        _page(4, "<page_number>12</page_number>\n# References\ntitle*.\nB."),
        _page(5, "C.\n## Data appendix\nOther material."),
        _page(6, "Next chapter.\nReferences\nD."),
    ]
    summaries = [
        _summary(5, "bibliography", "appendix"),
        _summary(4, "bibliography"),
        _summary(3, "content", "bibliography"),
    ]
    assert bibliography_text(pages, summaries) == "A. *Wrapped\ntitle*.\nB.\nC.\n\nD."


def test_headingless_excerpt_and_subgroups() -> None:
    text = "## Primary Sources\nA.\n## Secondary Sources\nB."
    assert bibliography_text([_page(7, text)], [_summary(7, "bibliography")]) == text
    assert bibliography_text([_page(7, text)], [_summary(2, "bibliography")]) == ""


def test_new_heading_wins_over_an_ambiguous_continuation() -> None:
    pages = [_page(0, "References\nA."), _page(1, "Prose.\n## References\nB.")]
    summaries = [_summary(1, "content", "bibliography")]
    assert bibliography_text(pages, summaries) == "A.\n\nB."


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ("## References\nA.", "Unrelated prose.\n## Appendix", "A."),
        ("# References\nA.", "References\nB.", "A.\nB."),
        ("Notes\n[^4]: First.", "More text.", ""),
        ("## References\nA.\n## Appendix\nTable.", "Prose.", "A."),
    ],
)
def test_content_is_not_a_continuation(first: str, second: str, expected: str) -> None:
    pages = [_page(0, first), _page(1, second)]
    assert bibliography_text(pages, [_summary(1, "content")]) == expected


@pytest.mark.parametrize(
    "flags", [{"error": "bad result"}, {"stale": True}, {"outcome": "placeholder"}]
)
def test_unusable_summary_neither_authorizes_nor_vetoes(flags: dict[str, Any]) -> None:
    summaries = [
        _summary(0, "bibliography", **flags),
        _summary(1, "table_of_contents", **flags),
    ]
    assert (
        bibliography_text([_page(0, "Text"), _page(1, "References\nA.")], summaries)
        == "A."
    )


def test_gaps_failures_and_blank_pages_break_continuations() -> None:
    pages = [
        _page(0, "References\nA."),
        _page(2, "Unrelated.\nAppendix"),
        _page(3, "References\nB."),
        _page(4, "References\nfailure", error="failed"),
        _page(5, "Unrelated.\nAppendix"),
        _page(6, "References\nC."),
        _page(7, "[empty page]"),
        _page(8, "Unrelated.\nAppendix"),
    ]
    summaries = [_summary(i, "bibliography", "appendix") for i in (2, 5, 8)]
    summaries.extend([_summary(4, "bibliography"), _summary(7, "bibliography")])
    assert bibliography_text(pages, summaries) == "A.\n\nB.\n\nC."


def test_contents_mentions_and_notes_cannot_supply_a_list() -> None:
    pages = [
        _page(0, "References\nOther chapters"),
        _page(1, "References  ...  13\nSee References.\n[^1]: A footnote."),
        _page(2, "Notes\n[^2]: Another note."),
        _page(3, "## Bibliography\n<page_number>31</page_number>"),
    ]
    summaries = [
        _summary(0, "table_of_contents", "bibliography"),
        _summary(2, "bibliography"),
    ]
    assert bibliography_text(pages, summaries) == ""


def test_nested_groups_and_combined_notes() -> None:
    body = "### Journal articles\nSmith.\n### Books\nJones."
    pages = [_page(0, f"## References\n{body}\n## About the author\nUnrelated.")]
    assert bibliography_text(pages, []) == body
    notes = "[^1]: Early work.\n[^2]: Later work."
    assert bibliography_text([_page(1, f"Notes and References\n{notes}")], []) == notes


def test_folio_tags_leave_the_rest_of_the_line_unchanged() -> None:
    text = (
        "<page_number>vi</page_number> References\n"
        "[1] Title.<page_number>7</page_number>"
    )
    assert bibliography_text([_page(0, text)], []) == "[1] Title."


def test_footnote_ends_only_its_page_and_the_next_scan_can_finish_the_list() -> None:
    pages = [
        _page(0, "Claim.[^1]\nReferences\nFirst.\n[^1]: Body note."),
        _page(1, "Last.\nAnhang\nTables."),
    ]
    summaries = [_summary(1, "bibliography", "appendix")]
    assert bibliography_text(pages, summaries) == "First.\nLast."


def test_unbounded_mixed_page_cannot_extend_a_list_to_the_next_scan() -> None:
    pages = [
        _page(0, "References\nFirst."),
        _page(1, "Ambiguous."),
        _page(2, "Unrelated.\nAnnexe"),
    ]
    summaries = [_summary(i, "bibliography", "content") for i in (1, 2)]
    assert bibliography_text(pages, summaries) == "First."


def test_group_change_keeps_the_end_of_the_previous_group() -> None:
    pages = [
        _page(0, "# Bibliography\n## Quellen\nFirst."),
        _page(1, "Kapitel 3\nLast.\n## Literatur\nOther."),
    ]
    summaries = [_summary(i, "bibliography") for i in (0, 1)]
    assert bibliography_text(pages, summaries) == "## Quellen\nFirst.\nLast.\n\nOther."


def test_only_a_lone_headingless_page_lacks_an_anchor() -> None:
    pages = [_page(0, "A."), _page(1, "B.")]
    summaries = [_summary(0, "bibliography"), _summary(1, "bibliography")]
    assert bibliography_text(pages[:1], summaries, require_anchor=True) == ""
    assert bibliography_text(pages, summaries, require_anchor=True) == "A.\nB."
    headed = [_page(0, "<page_number>vi</page_number> References\nA.")]
    assert bibliography_text(headed, [], require_anchor=True) == "A."
