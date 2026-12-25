"""Every input type and output option, recorded through ``run_tool``.

Goldens live under ``golden/inputs/<case>/``. All runs use the default OpenAI
schema path.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from autoexcerpter.common.sqlite import read_rows
from autoexcerpter.output.paths import ItemPaths
from autoexcerpter.output.store import DATABASE_NAME
from tests.characterization.adapter import RunResult, item_paths, run_tool
from tests.characterization.fakes import SUMMARY, TRANSCRIPTION, FakeLLM, FakeOpenAlex
from tests.characterization.golden import Normalizer
from tests.characterization.inputs import (
    make_image_folder,
    make_named_images,
    make_pdf,
)

Golden = Callable[[str, RunResult], None]

MIXED_IMAGE_NAMES = (
    "1.jpg",
    "2.jpeg",
    "3.png",
    "4.tif",
    "5.tiff",
    "6.bmp",
    "7.gif",
    "8.webp",
    "9.jpg",
    "10.png",
    "11.jpeg",
)

CONTEXT_FROM_ARGUMENT = "Focus on bread prices and urban wages."
CONTEXT_FILE_LINES = "Track grain prices.\nNote every wage series.\n"
CONTEXT_FILE_PROMPT = "Track grain prices., Note every wage series."
CONTEXT_FOLDER_TEXT = "Pay attention to market regulation."


def _case(name: str) -> str:
    return f"inputs/{name}"


def _input_root(tmp_path: Path) -> Path:
    folder = tmp_path / "in"
    folder.mkdir()
    return folder


def _assert_controlled_exit(result: RunResult, code: int) -> None:
    assert result.exit_code == code, result.stderr
    assert result.summary is not None
    assert result.summary["items_complete"] == 0
    assert result.summary["outputs"] == []
    assert result.calls() == []
    assert result.created == []


def _assert_items_complete(result: RunResult, count: int) -> None:
    assert result.exit_code == 0, result.stderr
    assert result.summary is not None
    assert result.summary["items_total"] == count
    assert result.summary["items_complete"] == count


def _output_names(result: RunResult) -> list[str]:
    """Return the names of the run's outputs; the database comes last."""
    assert result.summary is not None
    return [Path(path).name for path in result.summary["outputs"]]


def _final_names(paths: ItemPaths) -> set[str]:
    """Return the names of an item's transcription and summary files."""
    return {
        paths.transcription.name,
        paths.summary_md.name,
        paths.summary_docx.name,
    }


# ============================================================================
# Image folder
# ============================================================================
def test_image_folder_mixed_extensions_natural_order(
    tmp_path: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    folder = make_named_images(_input_root(tmp_path) / "book", MIXED_IMAGE_NAMES)

    result = run_tool(folder, llm=fake_llm, root=tmp_path, output_dir=tmp_path / "out")

    _assert_items_complete(result, 1)
    pages = list(range(len(MIXED_IMAGE_NAMES)))
    assert [call["page"] for call in result.calls(TRANSCRIPTION)] == pages
    assert [call["page"] for call in result.calls(SUMMARY)] == pages
    text = result.paths("book").transcription.read_text(encoding="utf-8")
    keys = [fake_llm.page(index).key for index in pages]
    positions = [text.index(key) for key in keys]
    assert positions == sorted(positions)
    golden(_case("image_folder_mixed_extensions"), result)


# ============================================================================
# Directory tree and selection
# ============================================================================
def _make_tree(tmp_path: Path) -> Path:
    tree = _input_root(tmp_path) / "tree"
    make_pdf(tree / "alpha.pdf", pages=2)
    make_pdf(tree / "sub" / "beta.pdf", pages=2)
    make_image_folder(tree / "scans", pages=2)
    make_image_folder(tree / "scans" / "thumbs", pages=1)
    return tree


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        pytest.param("all", ["alpha", "beta", "scans"], id="directory_all"),
        pytest.param("2", ["scans"], id="directory_select_number"),
        pytest.param("2-3", ["beta", "scans"], id="directory_select_range"),
        pytest.param("alph", ["alpha"], id="directory_select_name"),
    ],
)
def test_directory_tree_selection(
    tmp_path: Path,
    fake_llm: FakeLLM,
    golden: Golden,
    request: pytest.FixtureRequest,
    selection: str,
    expected: list[str],
) -> None:
    tree = _make_tree(tmp_path)

    result = run_tool(
        tree,
        llm=fake_llm,
        root=tmp_path,
        output_dir=tmp_path / "out",
        selection=selection,
        recursive=True,
    )

    _assert_items_complete(result, len(expected))
    names = _output_names(result)
    assert names[-1] == DATABASE_NAME
    assert set(names[:-1]) == set().union(
        *(_final_names(result.paths(name)) for name in expected)
    )
    assert "Skipping image folder" in result.stderr
    assert "nested under image folder" in result.stderr
    assert not any("thumbs" in str(path) for path in result.created)
    golden(_case(request.node.callspec.id), result)


def test_directory_tree_without_recursive_takes_the_top_level(
    tmp_path: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    tree = _make_tree(tmp_path)

    result = run_tool(tree, llm=fake_llm, root=tmp_path, output_dir=tmp_path / "out")

    _assert_items_complete(result, 2)
    assert set(_output_names(result)[:-1]) == _final_names(
        result.paths("alpha")
    ) | _final_names(result.paths("scans"))
    assert "1 item lies in subfolders that were not searched" in result.stderr
    golden(_case("directory_top_level"), result)


# ============================================================================
# Controlled exits
# ============================================================================
def test_directory_several_items_without_selection_exits_2(
    tmp_path: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    tree = _input_root(tmp_path) / "tree"
    make_pdf(tree / "alpha.pdf", pages=1)
    make_pdf(tree / "beta.pdf", pages=1)

    result = run_tool(
        tree, llm=fake_llm, root=tmp_path, output_dir=tmp_path / "out", selection=None
    )

    _assert_controlled_exit(result, 2)
    assert "none of --all, --select and --files" in result.stderr
    golden(_case("exit_several_items_without_selection"), result)


def test_directory_select_matching_nothing_exits_2(
    tmp_path: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    tree = _input_root(tmp_path) / "tree"
    make_pdf(tree / "alpha.pdf", pages=1)
    make_pdf(tree / "beta.pdf", pages=1)

    result = run_tool(
        tree,
        llm=fake_llm,
        root=tmp_path,
        output_dir=tmp_path / "out",
        selection="gamma",
    )

    _assert_controlled_exit(result, 2)
    assert "No items found matching 'gamma'" in result.stderr
    golden(_case("exit_select_matching_nothing"), result)


def test_directory_empty_exits_2(
    tmp_path: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    empty = _input_root(tmp_path) / "empty"
    empty.mkdir()

    result = run_tool(empty, llm=fake_llm, root=tmp_path, output_dir=tmp_path / "out")

    _assert_controlled_exit(result, 2)
    assert result.summary is not None
    assert result.summary["items_total"] == 0
    assert "No items found to process" in result.stderr
    golden(_case("exit_empty_directory"), result)


def test_directory_duplicate_output_stem_exits_2(
    tmp_path: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    tree = _input_root(tmp_path) / "tree"
    make_pdf(tree / "a" / "book.pdf", pages=1)
    make_pdf(tree / "b" / "book.pdf", pages=1)

    result = run_tool(
        tree, llm=fake_llm, root=tmp_path, output_dir=tmp_path / "out", recursive=True
    )

    _assert_controlled_exit(result, 2)
    assert result.summary is not None
    assert result.summary["items_total"] == 2
    assert "Duplicate output target" in result.stderr
    golden(_case("exit_duplicate_output_stem"), result)


# ============================================================================
# Output formats
# ============================================================================
def test_image_folder_summary_off(
    tmp_path: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    folder = make_image_folder(_input_root(tmp_path) / "book", pages=3)

    result = run_tool(
        folder,
        llm=fake_llm,
        root=tmp_path,
        output_dir=tmp_path / "out",
        summarize=False,
    )

    _assert_items_complete(result, 1)
    assert result.calls(SUMMARY) == []
    assert _output_names(result) == [
        result.paths("book").transcription.name,
        DATABASE_NAME,
    ]
    golden(_case("image_folder_summary_off"), result)


@pytest.mark.parametrize(
    ("docx", "markdown", "expected"),
    [
        pytest.param(
            True, False, ["transcription", "summary_docx"], id="pdf_docx_only"
        ),
        pytest.param(
            False, True, ["transcription", "summary_md"], id="pdf_markdown_only"
        ),
    ],
)
def test_pdf_summary_format_choice(
    tmp_path: Path,
    docs_dir: Path,
    fake_llm: FakeLLM,
    golden: Golden,
    request: pytest.FixtureRequest,
    docx: bool,
    markdown: bool,
    expected: list[str],
) -> None:
    """*expected* names the ``ItemPaths`` fields of the outputs, in order."""
    pdf = make_pdf(docs_dir / "doc.pdf", pages=3)

    result = run_tool(
        pdf,
        llm=fake_llm,
        root=tmp_path,
        output_dir=tmp_path / "out",
        docx=docx,
        markdown=markdown,
    )

    _assert_items_complete(result, 1)
    paths = result.paths("doc")
    assert _output_names(result) == [
        *(getattr(paths, field).name for field in expected),
        DATABASE_NAME,
    ]
    golden(_case(request.node.callspec.id), result)


def test_pdf_transcription_as_txt(
    tmp_path: Path, docs_dir: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    """The txt format changes the transcription's extension, not its text."""
    pdf = make_pdf(docs_dir / "doc.pdf", pages=2)
    as_md = run_tool(pdf, llm=fake_llm, root=tmp_path, output_dir=tmp_path / "md")
    fake_llm.reset_records()

    result = run_tool(
        pdf,
        llm=fake_llm,
        root=tmp_path,
        output_dir=tmp_path / "out",
        transcription_file_format="txt",
    )

    _assert_items_complete(result, 1)
    txt = item_paths("doc", tmp_path / "out", "txt").transcription
    assert _output_names(result) == [
        txt.name,
        "doc_summary.docx",
        "doc_summary.md",
        DATABASE_NAME,
    ]
    norm = Normalizer(tmp_path)
    md_text = norm.text(as_md.paths("doc").transcription.read_text(encoding="utf-8"))
    assert norm.text(txt.read_text(encoding="utf-8")) == md_text
    golden(_case("pdf_transcription_txt"), result)


# ============================================================================
# Output beside the input
# ============================================================================
def test_pdf_beside_input(tmp_path: Path, fake_llm: FakeLLM, golden: Golden) -> None:
    pdf = make_pdf(_input_root(tmp_path) / "doc.pdf", pages=2)

    result = run_tool(
        pdf, llm=fake_llm, root=tmp_path, output_dir=tmp_path / "out", beside_input=True
    )

    _assert_items_complete(result, 1)
    assert result.summary is not None
    assert {path.parent for path in map(Path, result.summary["outputs"])} == {
        pdf.parent
    }
    assert not (tmp_path / "out").exists()
    golden(_case("pdf_beside_input"), result)


def test_image_folder_beside_input(
    tmp_path: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    folder = make_image_folder(_input_root(tmp_path) / "book", pages=2)

    result = run_tool(
        folder,
        llm=fake_llm,
        root=tmp_path,
        output_dir=tmp_path / "out",
        beside_input=True,
    )

    _assert_items_complete(result, 1)
    assert result.summary is not None
    assert {path.parent for path in map(Path, result.summary["outputs"])} == {
        folder.parent
    }
    assert not (tmp_path / "out").exists()
    golden(_case("image_folder_beside_input"), result)


# ============================================================================
# Summary context
# ============================================================================
def _assert_context_in_summary_prompts(fake_llm: FakeLLM, expected: str) -> None:
    summary_prompts = fake_llm.system_prompts_for(SUMMARY)
    assert summary_prompts
    assert all(expected in prompt for prompt in summary_prompts)
    assert not any(expected in p for p in fake_llm.system_prompts_for(TRANSCRIPTION))


def test_pdf_context_from_argument(
    tmp_path: Path, docs_dir: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    pdf = make_pdf(docs_dir / "doc.pdf", pages=2)

    result = run_tool(
        pdf,
        llm=fake_llm,
        root=tmp_path,
        output_dir=tmp_path / "out",
        context=CONTEXT_FROM_ARGUMENT,
    )

    _assert_items_complete(result, 1)
    _assert_context_in_summary_prompts(fake_llm, CONTEXT_FROM_ARGUMENT)
    golden(_case("pdf_context_from_argument"), result)


def test_pdf_context_from_file_sidecar(
    tmp_path: Path, docs_dir: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    pdf = make_pdf(docs_dir / "doc.pdf", pages=2)
    (docs_dir / "doc_summary_context.txt").write_text(
        CONTEXT_FILE_LINES, encoding="utf-8", newline="\n"
    )

    result = run_tool(pdf, llm=fake_llm, root=tmp_path, output_dir=tmp_path / "out")

    _assert_items_complete(result, 1)
    _assert_context_in_summary_prompts(fake_llm, CONTEXT_FILE_PROMPT)
    golden(_case("pdf_context_from_file_sidecar"), result)


def test_image_folder_context_from_folder_sidecar(
    tmp_path: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    collection = _input_root(tmp_path) / "collection"
    folder = make_image_folder(collection / "book", pages=2)
    (collection.parent / "collection_summary_context.txt").write_text(
        CONTEXT_FOLDER_TEXT + "\n", encoding="utf-8", newline="\n"
    )

    result = run_tool(folder, llm=fake_llm, root=tmp_path, output_dir=tmp_path / "out")

    _assert_items_complete(result, 1)
    _assert_context_in_summary_prompts(fake_llm, CONTEXT_FOLDER_TEXT)
    golden(_case("image_folder_context_from_folder_sidecar"), result)


# ============================================================================
# OpenAlex enrichment
# ============================================================================
def test_disable_citations_preserves_the_transcribed_list(
    tmp_path: Path, docs_dir: Path, fake_llm: FakeLLM, fake_openalex: FakeOpenAlex
) -> None:
    pdf = make_pdf(docs_dir / "doc.pdf", pages=3)
    output = tmp_path / "out"
    result = run_tool(
        pdf,
        llm=fake_llm,
        root=tmp_path,
        output_dir=output,
        openalex=True,
        extra=("--no-citations",),
    )
    _assert_items_complete(result, 1)
    prompts = fake_llm.system_prompts_for(SUMMARY)
    assert prompts and all("skip citation extraction" in p for p in prompts)
    assert fake_openalex.requests == []
    database = output / DATABASE_NAME
    rows = read_rows(database, "page_summaries", order_by=["order_index"])
    assert [row["page_references"] for row in rows] == [None] * 3
    assert not read_rows(database, "document_citations", order_by=["position"])
    paths = result.paths("doc")
    bibliography = paths.transcription.read_text(encoding="utf-8").split(
        "## Bibliography\n\n"
    )[1]
    assert paths.summary_md.read_text(encoding="utf-8").endswith(
        "## References\n\n" + bibliography
    )


def test_citation_opt_out_preserves_previous_work_until_a_full_reset(
    tmp_path: Path, docs_dir: Path, fake_llm: FakeLLM
) -> None:
    pdf = make_pdf(docs_dir / "doc.pdf", pages=3)
    output = tmp_path / "out"
    database = output / DATABASE_NAME

    def index() -> list[dict[str, object]]:
        return read_rows(database, "document_citations", order_by=["position"])

    run_tool(pdf, llm=fake_llm, root=tmp_path, output_dir=output, pages="1-2")
    original = index()
    assert original
    for force in (False, True):
        result = run_tool(
            pdf,
            llm=fake_llm,
            root=tmp_path,
            output_dir=output,
            force=force,
            extra=("--no-citations",),
        )
        _assert_items_complete(result, 1)
        assert index() == ([] if force else original)
        rows = read_rows(database, "page_summaries", order_by=["order_index"])
        assert rows[2]["page_references"] is None
        assert any(row["page_references"] for row in rows[:2]) == (not force)


def test_pdf_openalex_enrichment(
    tmp_path: Path, docs_dir: Path, fake_llm: FakeLLM, golden: Golden
) -> None:
    pdf = make_pdf(docs_dir / "doc.pdf", pages=3)

    result = run_tool(
        pdf,
        llm=fake_llm,
        root=tmp_path,
        output_dir=tmp_path / "out",
        openalex=True,
    )

    _assert_items_complete(result, 1)
    markdown = result.paths("doc").summary_md.read_text(encoding="utf-8")
    transcription = result.paths("doc").transcription.read_text(encoding="utf-8")
    bibliography = transcription.split("## Bibliography\n\n")[1]
    assert markdown.endswith("## References\n\n" + bibliography)
    assert "openalex.org" not in markdown
    assert "doi.org" not in markdown
    rows = read_rows(
        tmp_path / "out" / DATABASE_NAME, "document_citations", order_by=["position"]
    )
    assert {row["url"] for row in rows} == {
        "https://doi.org/10.1006/exeh.2001.0775",
        "https://openalex.org/W1000000002",
        None,
    }

    cache_file = tmp_path / "state" / "openalex_cache.json"
    assert cache_file.is_file()
    cache = json.loads(cache_file.read_text(encoding="utf-8"))
    assert sorted(entry["url"] for entry in cache.values()) == [
        "https://doi.org/10.1006/exeh.2001.0775",
        "https://openalex.org/W1000000002",
    ]
    assert not (tmp_path / "home" / ".autoexcerpter").exists()
    golden(_case("pdf_openalex_enrichment"), result)


# ============================================================================
# No working files
# ============================================================================
@pytest.mark.parametrize("force", [False, True], ids=["resume", "force"])
def test_a_run_leaves_no_jsonl_and_no_working_folder(
    tmp_path: Path, docs_dir: Path, fake_llm: FakeLLM, force: bool
) -> None:
    pdf = make_pdf(docs_dir / "doc.pdf", pages=3)
    out = tmp_path / "out"

    result = run_tool(pdf, llm=fake_llm, root=tmp_path, output_dir=out, force=force)

    _assert_items_complete(result, 1)
    entries = sorted(path.name for path in out.iterdir())
    assert entries == sorted([*_final_names(result.paths("doc")), DATABASE_NAME])
    assert not any(path.is_dir() for path in out.iterdir())
    assert not list(tmp_path.rglob("*.jsonl"))
