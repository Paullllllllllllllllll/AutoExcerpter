"""Select bibliography sections from the stored transcription in scan order."""

from __future__ import annotations

import logging
import re
from typing import Any

from autoexcerpter.constants import is_blank_transcription
from autoexcerpter.rendering.page_tags import without_page_numbers

logger = logging.getLogger(__name__)

_START = {
    "references",
    "references cited",
    "bibliography",
    "works cited",
    "literature cited",
    "cited literature",
    "selected bibliography",
    "select bibliography",
    "bibliographical references",
    "bibliographic references",
    "notes and references",
    "literatur",
    "literaturverzeichnis",
    "quellen- und literaturverzeichnis",
    "bibliographie",
    "références",
    "références bibliographiques",
    "bibliografia",
    "bibliografía",
    "referencias",
    "referencias bibliográficas",
    "riferimenti bibliografici",
    "referências",
}
_GROUPS = {
    "primary sources",
    "secondary sources",
    "sources",
    "quellen",
    "printed sources",
    "archival sources",
    "secondary literature",
}
_END = re.compile(
    r"(?:appendix|appendices|supplement(?:ary material)?|anhang|annex(?:es?)?|"
    r"appendice|apéndice)(?:\s+(?:[a-z]|\d+|[ivxlcdm]+))?(?:\s*[:.-]\s+.*)?"
    r"|(?:chapter|kapitel|chapitre|capitolo|capítulo)\s+[\divxlcdm]+(?:[.: -].*)?"
    r"|acknowledg(?:e)?ments|notes|endnotes|index|conclusions?|danksagung|"
    r"anmerkungen|register|remerciements|ringraziamenti|notas|índice"
)
_SECTION_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)*|[ivxlcdm]+)[.):]?\s+")
_FOOTNOTE = re.compile(r"\s*(\[\^[^\]]+\]):")


def _heading(line: str) -> tuple[str, int]:
    text = line.strip()
    level = len(text) - len(text.lstrip("#"))
    if level and not text[level:].startswith((" ", "\t")):
        level = 0
    title = text[level:].strip(" \t#*_.:").casefold()
    return _SECTION_NUMBER.sub("", title).strip("*_ "), level


def _page_types(summary: dict[str, Any]) -> set[str]:
    if (
        summary.get("error")
        or summary.get("stale")
        or summary.get("outcome", "ok") != "ok"
    ):
        return set()
    info = summary.get("page_information")
    types = info.get("page_types") if isinstance(info, dict) else None
    if isinstance(types, str):
        return {types}
    return (
        {t for t in types if isinstance(t, str)} if isinstance(types, list) else set()
    )


def _section_end(
    lines: list[str], start: int, stop: int, title: str, level: int, pure: bool
) -> tuple[int, bool]:
    """Return the first excluded line and whether the list reaches the next scan."""
    for i in range(start, stop):
        name, depth = _heading(lines[i])
        if _END.fullmatch(name):
            return i, False
        if not pure and depth and (not level or depth <= level) and name not in _GROUPS:
            return i, False
        note = _FOOTNOTE.match(lines[i])
        if (
            note
            and title != "notes and references"
            and any(note[1] in line for line in lines[:start])
        ):
            # A footer belonging to the prose above the list ends only this scan.
            return i, True
    return stop, True


def _page_sections(
    text: str, types: set[str], continuing: bool
) -> tuple[str, bool, bool]:
    """Return the text, whether it joins the last page and whether it continues."""
    body = without_page_numbers(text).replace("\r\n", "\n").replace("\r", "\n")
    if not body.strip():
        return "", False, False
    lines = body.strip("\n").split("\n")
    pure = types == {"bibliography"}
    if (
        pure
        and continuing
        and re.fullmatch(
            r"(?:chapter|kapitel|chapitre|capitolo|capítulo)\s+[\divxlcdm]+",
            _heading(lines[0])[0],
        )
    ):
        lines.pop(0)
    openings = [i for i, line in enumerate(lines) if _heading(line)[0] in _START]
    # A virtual heading before line zero includes a headingless page or
    # the end of a list before a repeated heading. Mixed pages need an
    # explicit end, and prose before a new heading cannot be classified.
    if lines and not _FOOTNOTE.match(lines[0]):
        if pure and (not openings or (continuing and openings[0] > 0)):
            openings.insert(0, -1)
        elif not openings and continuing and "bibliography" in types:
            openings.append(-1)

    sections = []
    active = False
    for pos, i in enumerate(openings):
        title, level = _heading(lines[i]) if i >= 0 else ("", 0)
        stop = openings[pos + 1] if pos + 1 < len(openings) else len(lines)
        end, active = _section_end(lines, i + 1, stop, title, level, pure)
        if i < 0 and not pure and active:
            return "", False, False
        section = "\n".join(lines[i + 1 : end]).strip("\n")
        if section.strip():
            sections.append(section)
    joins = continuing and bool(openings) and openings[0] <= 0
    return "\n\n".join(sections), joins, active


def bibliography_text(
    transcriptions: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    *,
    require_anchor: bool = False,
) -> str:
    """Copy list text in scan order, using page types only for section boundaries.

    With *require_anchor* the result is empty unless a list has a recognized
    heading or runs on to the next scan.
    """
    types = {
        s["original_input_order_index"]: _page_types(s)
        for s in summaries
        if "original_input_order_index" in s
    }
    parts: list[str] = []
    next_index = None
    anchored = False
    for page in transcriptions:
        index = page.get("original_input_order_index")
        text = page.get("transcription")
        labels = types.get(index, set())
        continuing = next_index is not None and index == next_index
        next_index = None
        if (
            page.get("error")
            or not isinstance(text, str)
            or not text.strip()
            or is_blank_transcription(text)
            or "table_of_contents" in labels
        ):
            continue
        block, joins, active = _page_sections(text, labels, continuing)
        if block:
            # A lone headingless page is often a catalog or notes, not a list.
            anchored = anchored or continuing or _has_heading(text)
            if parts:
                parts.append("\n" if joins else "\n\n")
            parts.append(block)
        elif continuing and not active:
            logger.debug("No clear bibliography continuation at scan index %s", index)
        if active and isinstance(index, int):
            next_index = index + 1
    return "".join(parts) if anchored or not require_anchor else ""


def _has_heading(text: str) -> bool:
    lines = without_page_numbers(text).splitlines()
    return any(_heading(line)[0] in _START for line in lines)
