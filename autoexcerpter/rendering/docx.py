"""The DOCX summary of an item.

Builds a formatted Word document with structured summaries, including:
- LaTeX formulas as native Word equations (see ``rendering.equations``)
- Citation deduplication with OpenAlex hyperlinks
- Document structure overview with page ranges
- XML sanitization for safe DOCX output

The archive is reproducible: the same summaries and time give the same
bytes, since every zip member carries a fixed timestamp and the core
properties record the given time.
"""

from __future__ import annotations

import copy
import io
import logging
import re
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

from autoexcerpter.constants import (
    BODY_FONT_NAME,
    BODY_FONT_PT,
    BODY_SPACE_AFTER_PT,
    BULLET_FONT_PT,
    BULLET_HANGING_INDENT_CM,
    BULLET_LEFT_INDENT_CM,
    BULLET_SPACE_AFTER_PT,
    COLOR_BLACK,
    COLOR_METADATA_GRAY,
    COLOR_PAGE_HEADING,
    COLOR_REF_META_GRAY,
    COLOR_SECTION_RULE,
    FOOTER_FONT_PT,
    METADATA_FONT_PT,
    PAGE_HEADING_FONT_PT,
    PAGE_HEADING_SPACE_AFTER_PT,
    PAGE_HEADING_SPACE_BEFORE_PT,
    PAGE_HEIGHT_CM,
    PAGE_MARGIN_CM,
    PAGE_WIDTH_CM,
    REF_FONT_PT,
    REF_HANGING_INDENT_CM,
    REF_META_FONT_PT,
    REF_SPACE_AFTER_PT,
    SECTION_HEADING_FONT_PT,
    SECTION_HEADING_SPACE_AFTER_PT,
    SECTION_HEADING_SPACE_BEFORE_PT,
    TITLE_FONT_PT,
    TITLE_SPACE_AFTER_PT,
)
from autoexcerpter.rendering.citations import CitationManager, enrich_if_enabled
from autoexcerpter.rendering.equations import (
    add_math_to_paragraph,
    parse_latex_in_text,
)
from autoexcerpter.rendering.summary import (
    PAGE_TYPE_LABELS,
    STRUCTURE_PAGE_TYPE_ORDER,
    CitationSource,
    PageRenderData,
    RenderedCitation,
    SummaryData,
    collapse_internal_newlines,
    format_structure_page_range,
    prepare_summary_data,
    sanitize_for_xml,
)

logger = logging.getLogger(__name__)

ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
"""The timestamp of every member of a summary archive (the zip epoch)."""


def add_formatted_text_to_paragraph(paragraph: Any, text: str) -> None:
    """Add text to a paragraph, parsing and rendering LaTeX formulas."""
    segments = parse_latex_in_text(text)

    for content, segment_type in segments:
        if segment_type in ("latex_display", "latex_inline"):
            add_math_to_paragraph(
                paragraph, content, display=segment_type == "latex_display"
            )
        else:
            # Markdown **bold** and *italic* become run formatting rather than
            # literal asterisks.
            for kind, piece in parse_markdown_emphasis(content):
                run = paragraph.add_run(sanitize_for_xml(piece))
                if kind in ("bold", "bold_italic"):
                    run.bold = True
                if kind in ("italic", "bold_italic"):
                    run.italic = True


# The italic alternative requires non-space flanking characters, as CommonMark
# does: "a * b * c" is literal prose, not emphasis. Bold (**) is unchanged.
_MARKDOWN_EMPHASIS_PATTERN = re.compile(
    r"\*\*\*(?P<bold_italic>[^*]+)\*\*\*"
    r"|\*\*(?P<bold>[^*]+)\*\*"
    r"|\*(?P<italic>[^*\s](?:[^*]*[^*\s])?)\*"
)


def parse_markdown_emphasis(text: str) -> list[tuple[str, str]]:
    """Split text into ``(kind, content)`` segments by Markdown emphasis.

    *kind* is ``"text"``, ``"bold"``, ``"italic"`` or ``"bold_italic"``.
    Citation strings extracted by the LLM occasionally carry Markdown emphasis
    (e.g. ``*The American Economic Review, 87*(2)``), which the DOCX writer
    maps to run formatting.
    """
    segments: list[tuple[str, str]] = []
    last_end = 0
    for match in _MARKDOWN_EMPHASIS_PATTERN.finditer(text):
        if match.start() > last_end:
            segments.append(("text", text[last_end : match.start()]))
        if match.group("bold_italic") is not None:
            segments.append(("bold_italic", match.group("bold_italic")))
        elif match.group("bold") is not None:
            segments.append(("bold", match.group("bold")))
        else:
            segments.append(("italic", match.group("italic")))
        last_end = match.end()
    if last_end < len(text):
        segments.append(("text", text[last_end:]))
    return segments or [("text", text)]


def strip_markdown_emphasis(text: str) -> str:
    """Remove Markdown emphasis markers, keeping the emphasized text."""
    return _MARKDOWN_EMPHASIS_PATTERN.sub(
        lambda m: m.group("bold_italic") or m.group("bold") or m.group("italic"),
        text,
    )


def add_hyperlink(
    paragraph: Any, url: str, text: str, size_pt: float | None = None
) -> None:
    """Add a hyperlink to a paragraph in a DOCX document.

    When *size_pt* is set, the run is pinned to that point size (via ``w:sz``
    /``w:szCs`` half-points) so it matches sibling runs instead of inheriting
    the Normal style's default size.
    """
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rStyle = OxmlElement("w:rStyle")
    rStyle.set(qn("w:val"), "Hyperlink")
    rPr.append(rStyle)
    if size_pt is not None:
        half_points = str(int(size_pt * 2))
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), half_points)
        rPr.append(sz)
        szCs = OxmlElement("w:szCs")
        szCs.set(qn("w:val"), half_points)
        rPr.append(szCs)
    new_run.append(rPr)
    new_run.text = text
    hyperlink.append(new_run)

    paragraph._p.append(hyperlink)


def _rgb(color: int) -> RGBColor:
    """Build an :class:`RGBColor` from a ``0xRRGGBB`` integer."""
    return RGBColor((color >> 16) & 0xFF, (color >> 8) & 0xFF, color & 0xFF)


def _set_east_asian_font(element: Any, name: str) -> None:
    """Pin the East Asian font so Word does not substitute a different face.

    Also strips the theme-font attributes that the built-in Title/Heading styles
    carry on their ``w:rFonts`` element. Word and LibreOffice give ``*Theme``
    attributes precedence over an explicit ``w:ascii``/``w:hAnsi`` face, so
    without this the headings would render in the theme's major font (Calibri/
    Carlito) instead of the requested body face. ``w:cs`` is set for
    completeness so complex-script runs match too.
    """
    rpr = element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:cs"), name)
    for theme_attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        key = qn(f"w:{theme_attr}")
        if rfonts.get(key) is not None:
            del rfonts.attrib[key]


def _style_font(
    style: Any,
    *,
    size_pt: float,
    bold: bool | None = None,
    color: int | None = None,
    name: str = BODY_FONT_NAME,
) -> None:
    """Apply an explicit font to a named style (never rely on docx defaults)."""
    font = style.font
    font.name = name
    font.size = Pt(size_pt)
    if bold is not None:
        font.bold = bold
    if color is not None:
        font.color.rgb = _rgb(color)
        # Strip inherited theme colors so the explicit RGB always wins in Word.
        rpr = style.element.get_or_add_rPr()
        color_el = rpr.find(qn("w:color"))
        if color_el is not None:
            for attr in ("themeColor", "themeTint", "themeShade"):
                key = qn(f"w:{attr}")
                if color_el.get(key) is not None:
                    del color_el.attrib[key]
    _set_east_asian_font(style.element, name)


def _clear_style_borders(style: Any) -> None:
    """Remove any paragraph border defined on a style (e.g. Title underline)."""
    ppr = style.element.get_or_add_pPr()
    for existing in ppr.findall(qn("w:pBdr")):
        ppr.remove(existing)


def _set_style_bottom_border(style: Any, color: int) -> None:
    """Give a style a thin gray bottom border used as a visual section rule."""
    ppr = style.element.get_or_add_pPr()
    for existing in ppr.findall(qn("w:pBdr")):
        ppr.remove(existing)
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")  # eighths of a point -> ~0.5 pt
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), f"{color:06X}")
    pbdr.append(bottom)
    ppr.append(pbdr)


def _apply_document_styles(document: Any) -> None:
    """Define the summary document's typography once, on named styles.

    Sets Normal (body), Title, Heading 1 (section headings), Heading 2 (per-page
    headings), and List Bullet so downstream paragraphs need no per-run
    formatting. Concrete sizes, colors, and spacing live in
    ``autoexcerpter.constants``.
    """
    styles = document.styles

    normal = styles["Normal"]
    _style_font(normal, size_pt=BODY_FONT_PT, bold=False, color=COLOR_BLACK)
    npf = normal.paragraph_format
    npf.space_before = Pt(0)
    npf.space_after = Pt(BODY_SPACE_AFTER_PT)
    npf.line_spacing = 1.0
    npf.alignment = WD_PARAGRAPH_ALIGNMENT.LEFT

    title = styles["Title"]
    _style_font(title, size_pt=TITLE_FONT_PT, bold=True, color=COLOR_BLACK)
    _clear_style_borders(title)
    tpf = title.paragraph_format
    tpf.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    tpf.space_before = Pt(0)
    tpf.space_after = Pt(TITLE_SPACE_AFTER_PT)

    section_heading = styles["Heading 1"]
    _style_font(
        section_heading,
        size_pt=SECTION_HEADING_FONT_PT,
        bold=True,
        color=COLOR_BLACK,
    )
    _set_style_bottom_border(section_heading, COLOR_SECTION_RULE)
    shp = section_heading.paragraph_format
    shp.space_before = Pt(SECTION_HEADING_SPACE_BEFORE_PT)
    shp.space_after = Pt(SECTION_HEADING_SPACE_AFTER_PT)
    shp.keep_with_next = True

    page_heading = styles["Heading 2"]
    _style_font(
        page_heading,
        size_pt=PAGE_HEADING_FONT_PT,
        bold=True,
        color=COLOR_PAGE_HEADING,
    )
    php = page_heading.paragraph_format
    php.space_before = Pt(PAGE_HEADING_SPACE_BEFORE_PT)
    php.space_after = Pt(PAGE_HEADING_SPACE_AFTER_PT)
    php.keep_with_next = True

    bullet = styles["List Bullet"]
    _style_font(bullet, size_pt=BULLET_FONT_PT, color=COLOR_BLACK)
    bpf = bullet.paragraph_format
    bpf.left_indent = Cm(BULLET_LEFT_INDENT_CM)
    bpf.first_line_indent = -Cm(BULLET_HANGING_INDENT_CM)
    bpf.space_before = Pt(0)
    bpf.space_after = Pt(BULLET_SPACE_AFTER_PT)


def _add_page_number_footer(section: Any) -> None:
    """Add a bottom-right page-number field to a section footer."""
    footer = section.footer
    footer.is_linked_to_previous = False
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_PARAGRAPH_ALIGNMENT.RIGHT
    run = paragraph.add_run()
    run.font.name = BODY_FONT_NAME
    run.font.size = Pt(FOOTER_FONT_PT)
    _set_east_asian_font(run._r, BODY_FONT_NAME)

    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)


def _configure_page(document: Any) -> None:
    """Apply A4 geometry, uniform margins, and a page-number footer."""
    for section in document.sections:
        section.page_width = Cm(PAGE_WIDTH_CM)
        section.page_height = Cm(PAGE_HEIGHT_CM)
        section.top_margin = Cm(PAGE_MARGIN_CM)
        section.bottom_margin = Cm(PAGE_MARGIN_CM)
        section.left_margin = Cm(PAGE_MARGIN_CM)
        section.right_margin = Cm(PAGE_MARGIN_CM)
        _add_page_number_footer(section)


def docx_summary(
    summary_results: list[dict[str, Any]],
    document_name: str,
    citation_manager: CitationSource | None = None,
    data: Any = None,
    *,
    generated: datetime,
) -> bytes:
    """Return the DOCX summary of structured summary results as an archive.

    Output order:
    1. Title + Metadata
    2. Document Structure (page type overview)
    3. Content Summaries (in document order)
    4. Consolidated References

    When *citation_manager* (a citation manager or the stored citations) and
    *data* are supplied by the pipeline they are already consolidated and
    OpenAlex-enriched, so this writer renders them as-is (one enrichment pass
    per item, shared with the Markdown writer). When called standalone they
    are built (with default OpenAlex options) and enriched here. *generated*
    is the time the metadata line and the core properties record.
    """
    if citation_manager is None or data is None:
        citation_manager = CitationManager()
        data = prepare_summary_data(summary_results, citation_manager)
        citation_manager.consolidate()
        enrich_if_enabled(citation_manager)

    document = Document()
    _apply_document_styles(document)
    _configure_page(document)
    style_ids = _resolve_style_ids(document)

    _write_title(document, document_name, data, style_ids, generated)
    _write_structure(document, data.page_type_pages, style_ids)
    _write_page_summaries(document, data.page_render_items, style_ids)
    _write_references(document, citation_manager, style_ids)
    return _archive(document, generated)


@dataclass(frozen=True)
class _StyleIds:
    """Resolved ids of the paragraph styles the summary uses."""

    title: str
    heading1: str
    heading2: str
    bullet: str


def _resolve_style_ids(document: Any) -> _StyleIds:
    """Resolve the paragraph style ids once per document.

    python-docx's name-based style assignment (add_heading or
    add_paragraph(style=...)) rescans the built-in style catalog on every
    paragraph; setting ``paragraph._p.style = id`` directly avoids that
    O(paragraphs x catalog) cost and produces identical document.xml.
    """
    styles = document.styles
    return _StyleIds(
        title=styles["Title"].style_id,
        heading1=styles["Heading 1"].style_id,
        heading2=styles["Heading 2"].style_id,
        bullet=styles["List Bullet"].style_id,
    )


def _write_title(
    document: Any,
    document_name: str,
    data: SummaryData,
    style_ids: _StyleIds,
    generated: datetime,
) -> None:
    """Write the title and the centered metadata line."""
    title = document.add_paragraph(sanitize_for_xml(document_name))
    title._p.style = style_ids.title
    title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

    metadata = (
        f"Processed {generated:%Y-%m-%d %H:%M}"
        f" | {data.content_page_count} content pages"
        f" | {data.source_page_count} total pages"
    )
    meta_paragraph = document.add_paragraph()
    meta_paragraph.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    meta_paragraph.paragraph_format.space_after = Pt(TITLE_SPACE_AFTER_PT)
    meta_run = meta_paragraph.add_run(metadata)
    meta_run.font.name = BODY_FONT_NAME
    meta_run.font.size = Pt(METADATA_FONT_PT)
    meta_run.font.color.rgb = _rgb(COLOR_METADATA_GRAY)


def _write_structure(
    document: Any,
    page_type_pages: dict[str, list[tuple[int, str]]],
    style_ids: _StyleIds,
) -> None:
    """Write the Document Structure section when any page type has pages."""
    if not any(pages for pages in page_type_pages.values()):
        return
    structure_heading = document.add_paragraph("Document Structure")
    structure_heading._p.style = style_ids.heading1

    for pt in STRUCTURE_PAGE_TYPE_ORDER:
        pages = page_type_pages.get(pt, [])
        if pages:
            label = PAGE_TYPE_LABELS.get(pt, pt.replace("_", " ").title())
            page_range = format_structure_page_range(pages)
            struct_para = document.add_paragraph()
            label_run = struct_para.add_run(f"{label}: ")
            label_run.bold = True
            struct_para.add_run(page_range)


def _add_paragraph(document: Any) -> Any:
    """Add an empty paragraph before the body's closing section properties.

    ``document.add_paragraph`` searches the whole body for them each time.
    """
    element = OxmlElement("w:p")
    body = document.element.body
    body[-1].addprevious(element)
    return Paragraph(element, document._body)


def _write_page_summaries(
    document: Any, page_render_items: list[PageRenderData], style_ids: _StyleIds
) -> None:
    """Write one heading and its bullet points per summarized page."""
    for page_item in page_render_items:
        # The heading is the one string not sanitized before it gets here: a
        # lenient endpoint can return a page_number carrying an XML-illegal
        # control character, which would fail the entire save.
        page_heading = _add_paragraph(document)
        page_heading.add_run(sanitize_for_xml(page_item.heading_text))
        page_heading._p.style = style_ids.heading2

        for point in page_item.bullet_points:
            paragraph = _add_paragraph(document)
            paragraph._p.style = style_ids.bullet
            add_formatted_text_to_paragraph(
                paragraph, collapse_internal_newlines(point)
            )


# The w:pPr and w:rPr elements of the reference formats, keyed by format.
type _Formats = dict[tuple[Any, ...], Any]


def _write_references(
    document: Any, citation_manager: CitationSource, style_ids: _StyleIds
) -> None:
    """Write the Consolidated References section on a new page."""
    citations_with_pages = citation_manager.get_citations_with_pages()
    if not citations_with_pages:
        return
    logger.info(
        "Processing %d unique citations for consolidated references section",
        len(citations_with_pages),
    )

    document.add_page_break()
    references_heading = document.add_paragraph("Consolidated References")
    references_heading._p.style = style_ids.heading1

    note_text = (
        "The following references were extracted from the document and "
        "consolidated. Duplicate citations have been merged, showing all "
        "pages where each citation appears. Where available, hyperlinks "
        "provide access to extended metadata via OpenAlex."
    )
    note_paragraph = document.add_paragraph()
    note_run = note_paragraph.add_run(note_text)
    note_run.italic = True
    note_run.font.size = Pt(METADATA_FONT_PT)
    note_run.font.color.rgb = _rgb(COLOR_METADATA_GRAY)

    formats: _Formats = {}
    for idx, (citation, page_range_str) in enumerate(citations_with_pages, start=1):
        _write_reference(document, idx, citation, page_range_str, formats)


def _reference_paragraph(document: Any, formats: _Formats) -> Any:
    """Add a reference paragraph with the hanging indent of the references.

    The first one sets its properties through python-docx; later ones get a
    copy of the resulting ``w:pPr``, the same XML at a fraction of the cost.
    """
    paragraph = _add_paragraph(document)
    ppr = formats.get(("paragraph",))
    if ppr is not None:
        paragraph._p.insert(0, copy.deepcopy(ppr))
        return paragraph
    rpf = paragraph.paragraph_format
    rpf.left_indent = Cm(REF_HANGING_INDENT_CM)
    rpf.first_line_indent = -Cm(REF_HANGING_INDENT_CM)
    rpf.space_after = Pt(REF_SPACE_AFTER_PT)
    formats[("paragraph",)] = copy.deepcopy(paragraph._p.pPr)
    return paragraph


def _reference_run(
    paragraph: Any,
    text: str,
    formats: _Formats,
    *,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    color: int | None = None,
) -> None:
    """Add a run of *text*, its ``w:rPr`` built once per format and then copied."""
    if "\t" in text or "\r" in text or "\n" in text:
        run = paragraph.add_run(text)
    else:
        # The single w:t that python-docx writes for text without tabs or
        # breaks, without its per-character scan.
        run = paragraph.add_run()
        if text:
            run._r.add_t(text)
    key = (size_pt, bold, italic, color)
    rpr = formats.get(key)
    if rpr is not None:
        run._r.insert(0, copy.deepcopy(rpr))
        return
    if bold:
        run.bold = True
    if italic:
        run.italic = True
    run.font.size = Pt(size_pt)
    if color is not None:
        run.font.color.rgb = _rgb(color)
    formats[key] = copy.deepcopy(run._r.rPr)


def _write_reference(
    document: Any,
    idx: int,
    citation: RenderedCitation,
    page_range_str: str,
    formats: _Formats,
) -> None:
    """Write one numbered reference with its pages and OpenAlex metadata."""
    ref_paragraph = _reference_paragraph(document, formats)
    _reference_run(ref_paragraph, f"[{idx}] ", formats, size_pt=REF_FONT_PT, bold=True)

    citation_text = sanitize_for_xml(collapse_internal_newlines(citation.raw_text))

    if citation.url:
        # A hyperlink is a single styled run; drop emphasis markers.
        add_hyperlink(
            ref_paragraph,
            citation.url,
            strip_markdown_emphasis(citation_text),
            size_pt=REF_FONT_PT,
        )
    else:
        for kind, content in parse_markdown_emphasis(citation_text):
            _reference_run(
                ref_paragraph,
                content,
                formats,
                size_pt=REF_FONT_PT,
                bold=kind in ("bold", "bold_italic"),
                italic=kind in ("italic", "bold_italic"),
            )

    if page_range_str:
        _reference_run(
            ref_paragraph,
            f" ({page_range_str})",
            formats,
            size_pt=REF_FONT_PT,
            italic=True,
        )

    if citation.metadata:
        meta_info_parts = []
        if citation.doi:
            meta_info_parts.append(f"DOI: {citation.doi}")
        if citation.metadata.get("publication_year"):
            meta_info_parts.append(f"Year: {citation.metadata['publication_year']}")

        if meta_info_parts:
            _reference_run(
                ref_paragraph,
                f" [{', '.join(meta_info_parts)}]",
                formats,
                size_pt=REF_META_FONT_PT,
                italic=True,
                color=COLOR_REF_META_GRAY,
            )


def _archive(document: Any, generated: datetime) -> bytes:
    """Return *document* as DOCX bytes that depend only on its content.

    The core properties record *generated* as creation and modification
    time; every zip member gets :data:`ZIP_TIMESTAMP`.
    """
    moment = generated.astimezone(UTC).replace(tzinfo=None, microsecond=0)
    properties = document.core_properties
    properties.created = moment
    properties.modified = moment
    properties.revision = 1
    saved = io.BytesIO()
    document.save(saved)
    fixed = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(saved.getvalue())) as source,
        zipfile.ZipFile(fixed, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for member in source.infolist():
            info = zipfile.ZipInfo(member.filename, date_time=ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = member.external_attr
            target.writestr(info, source.read(member.filename))
    return fixed.getvalue()
