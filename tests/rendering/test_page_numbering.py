"""Page numbers of a document: anchors, runs, gaps, spreads and misreads.

Documents are written as one word per scan: ``12`` is a printed arabic page,
``12r`` a roman one, ``-`` a page without a number, ``12+13`` a two-page spread
with the model's end number (``12+`` without one) and ``:preface`` names the
page types of a scan that is not plain content.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import pytest

from autoexcerpter.rendering.page_numbering import PageNumberProcessor

FIGURES = "figures_tables_sources"


def _scan(index: int, word: str) -> dict[str, Any]:
    """Return the summary result that *word* describes."""
    page, _, types = word.partition(":")
    match = re.fullmatch(r"(?:(\d+)(r?)|-)(?:(\+)(\d*))?", page)
    assert match, word
    number, roman, spread, end = match.groups()
    kind = "none" if number is None else "roman" if roman else "arabic"
    return {
        "original_input_order_index": index,
        "page_information": {
            "page_number_integer": None if number is None else int(number),
            "page_number_type": kind,
            "is_two_page_spread": spread is not None,
            "page_number_integer_end": int(end) if end else None,
            "page_types": types.split(",") if types else ["content"],
        },
        "bullet_points": ["A point."],
    }


def _word(result: dict[str, Any]) -> str:
    """Return the word of a numbered result, without its page types."""
    info = result["page_information"]
    number, end = info["page_number_integer"], info["page_number_integer_end"]
    assert (number is None) == (info["page_number_type"] == "none")
    word = "-" if number is None else str(number)
    word += "r" if info["page_number_type"] == "roman" else ""
    assert number is None or info["is_two_page_spread"] == (end is not None)
    return word + (f"+{end}" if end is not None else "")


def _numbered(document: str, indices: Sequence[int] | None = None) -> str:
    """Number *document*, whose scans have the positions *indices*."""
    words = document.split()
    positions = range(len(words)) if indices is None else indices
    results = [_scan(i, w) for i, w in zip(positions, words, strict=True)]
    adjusted = PageNumberProcessor().adjust_and_sort_page_numbers(results)
    assert [r["original_input_order_index"] for r in adjusted] == sorted(positions)
    return " ".join(_word(result) for result in adjusted)


KEPT: dict[str, str] = {
    "an empty document": "",
    "a consecutive run": "1 2 3 4",
    "roman and arabic runs of two sections": "10r:preface 11r:preface 12r:preface "
    "1 2 3",
    "roman and arabic runs of one section": "7r 8r 9r 1 2",
    "short runs of two numbering types": "8r:preface 9r:preface 1 2",
    "leading pages without a number": f"-:{FIGURES} -:{FIGURES} -:preface "
    "10r:preface 11r:preface 12r:preface 1 2 3",
    "an unnumbered page between numbering types": "10r:preface - 2 3",
    "one number read on every page, without a run": "1 1 1 1",
    "foliation on the rectos only": "1 - 2 - 3 - 4 - 5",
    "an excerpt with a page gap": "10 11 12 30 31 32",
    # Pages 12-16 repeat, then two pages are missing.
    "a long repeat before the offset returns": "10 11 12 13 12 13 14 15 16 19 20",
    # A PDF repeats pp. 274-275; pp. 279-281 print no number.
    "repeated and unprinted pages": "270 271 272 273 274 275 274 275 276 277 278 "
    "- - - 282 283",
    "an unnumbered table leaf between two runs": "141 142 143 - 143 144 145",
    # The scattered apparatus page stays where it was scanned.
    "an appendix page before the content": "-:appendix - - - -:appendix -:appendix",
    "figure pages inside the body": f"1 2 3 4:{FIGURES} 5 6 7 8:{FIGURES}",
    "a failed page inside the body": "1 2 -:other 40 41",
    "a spread inside a run": "10 11+12 13",
    # Spreads of a book scanned open, one read as page 28 alone.
    "spreads around a single page": "22+23 24+25 26+27 28 30+31 32+33",
    "a spread scanned twice": "10+11 12+13 12+13 14+15",
}
"""Documents whose numbers stay as the model read them."""

CORRECTED: dict[str, tuple[str, str]] = {
    "the run wins over misread pages at both ends": ("5 1 2 3 4 10", "- 1 2 3 4 5"),
    "a chapter opening read as roman i": (
        "7r:preface 8r:preface 1r 2 3 4",
        "7r 8r 1 2 3 4",
    ),
    "a misread page inside a run": ("10 11 99 13 14", "10 11 12 13 14"),
    "a misread run between runs of one offset": (
        "10 11 31 32 14 15",
        "10 11 12 13 14 15",
    ),
    "a roman-typed page inside an arabic run": (
        "90 91 92 11r 94 95",
        "90 91 92 93 94 95",
    ),
    "a plate takes the number of its place": (
        f"29 30 31 52r:{FIGURES} 33 34 35",
        "29 30 31 32 33 34 35",
    ),
    "a gap inferred into a lone section": ("5 -:appendix 7", "5 6 7"),
    "a failed page between numbered pages": ("1 2 -:other 4 5", "1 2 3 4 5"),
    "a spread with a wrong start": ("10 11 12 99+100 15", "10 11 12 13+14 15"),
    # Each page carries the volume's folio and a reprinted source's page.
    "a second pagination is no spread": (
        "16+133 17+134 18+135 19 20+213",
        "16 17 18 19 20",
    ),
    "a signature mark before the folio": (
        "753 754 755 756 15+757 758 759",
        "753 754 755 756 757 758 759",
    ),
    # Section numbers 4 and 5 come back as spreads ending in the folio.
    "section numbers beside roman folios": (
        "15r:preface 4+16 5+17 18r 19r:preface 7+20",
        "15r 16r 17r 18r 19r 20r",
    ),
    "a false run of section numbers": (
        "15r:preface 4 5 18r 19r:preface 21r",
        "15r 16r 17r 18r 19r 21r",
    ),
}
"""Documents with misread numbers, and the numbers they get."""


def test_documents_whose_numbers_are_kept() -> None:
    expected = {
        name: " ".join(word.partition(":")[0] for word in document.split())
        for name, document in KEPT.items()
    }
    assert {name: _numbered(document) for name, document in KEPT.items()} == expected


def test_documents_whose_misread_numbers_are_corrected() -> None:
    numbered = {name: _numbered(read) for name, (read, _) in CORRECTED.items()}
    assert numbered == {name: expected for name, (_, expected) in CORRECTED.items()}


def test_results_come_back_in_scan_order() -> None:
    assert _numbered("4 1 3 2", [3, 0, 2, 1]) == "1 2 3 4"


@pytest.mark.parametrize(
    ("document", "indices", "expected"),
    [
        # Pages 2 and 7 stay 2 and 7 beside the run 15-17.
        ("2 7 15 16 17", [1, 6, 14, 15, 16], "2 7 15 16 17"),
        # The misread number is corrected within its block, across the spread;
        # the pages after the gap keep their own numbers.
        ("1 2+3 40 5 8 9", [0, 1, 2, 3, 6, 7], "1 2+3 4 5 8 9"),
        # An omitted spread does not shift the later scans.
        ("1+2 9+10", [0, 4], "1+2 9+10"),
    ],
    ids=["printed-numbers", "spread-before-a-gap", "omitted-spread"],
)
def test_a_page_selection_keeps_the_width_of_its_gaps(
    document: str, indices: list[int], expected: str
) -> None:
    assert _numbered(document, indices) == expected


def _inferred(document: str, indices: Sequence[int] | None = None) -> tuple[int, str]:
    """Infer the unnumbered pages of *document*; return the count and the words."""
    words = document.split()
    parsed: list[dict[str, Any]] = []
    for index, word in zip(indices or range(len(words)), words, strict=True):
        info = _scan(index, word)["page_information"]
        parsed.append(
            {
                "original_input_order_index": index,
                "model_page_number_int": info["page_number_integer"],
                "page_number_type": info["page_number_type"],
                "page_types": info["page_types"],
                "is_genuinely_unnumbered": info["page_number_integer"] is None,
                "span": 2 if info["is_two_page_spread"] else 1,
                "data": {},
            }
        )
    count = PageNumberProcessor().infer_unnumbered_page_numbers(parsed)
    found = []
    for page in parsed:
        number = page["model_page_number_int"]
        assert page["is_genuinely_unnumbered"] == (number is None)
        roman = "r" if page["page_number_type"] == "roman" else ""
        found.append("-" if number is None else f"{number}{roman}")
    return count, " ".join(found)


def test_a_page_is_inferred_only_between_two_numbered_neighbors() -> None:
    documents = {
        "5 - 7": (1, "5 6 7"),
        "7r - 9r": (1, "7r 8r 9r"),
        # An unnumbered spread between 5 and 8 holds pages 6 and 7.
        "5 -+ 8": (1, "5 6 8"),
        "12r:preface - 2": (0, "12r - 2"),
        # The number before the next page is claimed.
        "1 - 2": (0, "1 - 2"),
        "- 1": (0, "- 1"),
        "- 5r": (0, "- 5r"),
        "- - 2": (0, "- - 2"),
        "5 -": (0, "5 -"),
        "9r -": (0, "9r -"),
        "- -": (0, "- -"),
        "": (0, ""),
    }
    assert {document: _inferred(document) for document in documents} == documents


def test_inference_follows_the_scan_positions() -> None:
    assert _inferred("7 5 -", [2, 0, 1]) == (1, "7 5 6")
    assert _inferred("12r - 2", [0, 1, 2]) == (0, "12r - 2")
    assert _inferred("5 - 7", [0, 1, 5]) == (0, "5 - 7")


def _parsed(**info: Any) -> tuple[Any, ...]:
    page = {"page_number_type": "arabic", "page_types": ["content"], **info}
    return PageNumberProcessor().parse_page_information(
        {"original_input_order_index": 0, "page_information": page}
    )


def test_a_spread_ends_one_page_after_its_start() -> None:
    def spread(number: int | None, flag: bool | None, end: int | None) -> Any:
        flags = {} if flag is None else {"is_two_page_spread": flag}
        kind = "arabic" if number is not None else "none"
        page, _, _, unnumbered, is_spread, last = _parsed(
            page_number_integer=number,
            page_number_integer_end=end,
            page_number_type=kind,
            **flags,
        )
        return page, unnumbered, is_spread, last

    assert spread(11, True, 99) == (11, False, True, 12)
    assert spread(11, True, None) == (11, False, True, 12)
    assert spread(11, False, 12) == (11, False, False, None)
    assert spread(5, None, None) == (5, False, False, None)
    assert spread(None, True, None) == (None, True, True, None)


def test_a_number_that_is_no_integer_is_read_or_dropped() -> None:
    """ "12" is page 12; a bool and free text leave the page unnumbered."""
    read = [_parsed(page_number_integer=n)[0::3][:2] for n in ("12", True, "n. pag.")]
    assert read == [(12, False), (None, True), (None, True)]


def test_page_types_lose_their_debris() -> None:
    """Non-string entries, as from a corrupt log, are filtered out."""
    entries: dict[str, list[Any]] = {
        "debris": [{"bad": "debris"}],
        "mixed": ["preface", {"bad": "debris"}, 42],
        "clean": ["appendix", "content"],
    }
    assert {
        name: _parsed(page_number_visible=True, page_types=types)[2]
        for name, types in entries.items()
    } == {
        "debris": ["content"],
        "mixed": ["preface"],
        "clean": ["appendix", "content"],
    }


def test_failed_and_blank_pages_belong_to_the_content_section() -> None:
    """A real other section keeps its type, so that content cannot renumber it."""
    section = PageNumberProcessor()._get_primary_section_type
    assert [section([name]) for name in ("other", "blank", "toc")] == [
        "content",
        "content",
        "toc",
    ]


@pytest.mark.parametrize(
    ("pages", "longest"),
    [
        # A spread advances the page number and the position by two.
        ([(10, 0, 1), (11, 1, 2), (13, 3, 1)], [10, 11, 13]),
        # A page one after a spread's start breaks the run.
        ([(10, 0, 2), (11, 1, 1), (12, 2, 1)], [11, 12]),
    ],
    ids=["spread-inside", "spread-not-honored"],
)
def test_a_run_advances_by_the_span_of_each_page(
    pages: list[tuple[int, int, int]], longest: list[int]
) -> None:
    items = [
        {
            "model_page_number_int": number,
            "virtual_pos": position,
            "span": span,
            "original_input_order_index": index,
        }
        for index, (number, position, span) in enumerate(pages)
    ]
    run = PageNumberProcessor().find_longest_consecutive_sequence(items)
    assert [item["model_page_number_int"] for item in run] == longest
