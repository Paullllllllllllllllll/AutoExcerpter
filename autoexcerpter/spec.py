"""The run specification and the option table that builds it.

``OPTIONS`` is the single source of run options: the CLI parser, the settings
``defaults`` block and the equivalent command line all derive from it. Model
options exist three times: the unprefixed flag sets both phases, and the
``--transcription-*`` and ``--summary-*`` flags override one phase. Image
options left unset take the provider's recommended value
(:func:`recommended_images`). :func:`model_suggestions` lists model names
per provider for the front ends; any other name is accepted.

``--schemas-dir`` of ``run``, ``batch check`` and ``ui`` names a folder
whose ``transcription_schema.json`` and ``summary_schema.json`` replace the
packaged schemas (:mod:`autoexcerpter.llm.schemas`). The flag fills no spec
field; its folders join the settings' list instead
(:meth:`~autoexcerpter.settings.Settings.with_folders`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

from autoexcerpter.common.image_presets import (
    FAMILY_PRESETS,
    DetailCheck,
    DetailRules,
    ImagePresets,
)
from autoexcerpter.common.options import (
    Kind,
    Option,
    OptionTable,
    Resolved,
    Source,
)
from autoexcerpter.common.polling import DEFAULT_POLL_MINUTES, wait_options
from autoexcerpter.common.selection import parse_page_range
from autoexcerpter.common.standard_options import (
    DRY_RUN_HELP,
    IMAGE_DETAILS,
    IMAGE_FORMATS,
    JSON_HELP,
    MODEL_FIELDS,
    REASONING_EFFORTS,
    RESPONSE_FORMATS,
    SERVICE_TIERS,
    VERBOSITIES,
    Dpi,
    abandon_option,
    adopt_option,
    batch_cancel_options,
    batch_ids_option,
    batch_option,
    check_input_option,
    concurrency_option,
    dry_run_option,
    force_option,
    image_options,
    json_option,
    model_options,
    nonempty_text,
    openrouter_provider_options,
    output_options,
    positive_int,
    render_options,
    settings_option,
)
from autoexcerpter.providers import (
    PROVIDERS,
    implied_provider,
    infer_provider,
    split_provider_prefix,
)

__all__ = [
    "BATCH_CANCEL_OPTIONS",
    "BATCH_CHECK_OPTIONS",
    "CANDIDATES_OPTIONS",
    "CONTEXT_AUTO",
    "CONTEXT_NONE",
    "DEFAULT_FORMATS",
    "DEFAULT_MODEL",
    "DROP_OPTIONS",
    "EXTENSION_COMMANDS",
    "IMAGE_DETAILS",
    "IMAGE_FORMATS",
    "IMAGE_PRESETS",
    "MODEL_SUGGESTIONS",
    "OPTIONS",
    "OUTPUT_FORMATS",
    "PHASES",
    "RENDER_FORMATS",
    "RENDER_OPTIONS",
    "PROVIDERS",
    "REDO_KINDS",
    "REASONING_EFFORTS",
    "RESPONSE_FORMATS",
    "SERVICE_TIERS",
    "SUMMARY_FORMATS",
    "TRANSCRIPTION_FORMATS",
    "VERBOSITIES",
    "BatchCancelSpec",
    "BatchCheckSpec",
    "CandidatesSpec",
    "CitationSpec",
    "CommandSpec",
    "Dpi",
    "DropSpec",
    "ImageSpec",
    "InputSpec",
    "ModelSpec",
    "OutputSpec",
    "RenderSpec",
    "Resolution",
    "RunControl",
    "RunSpec",
    "SpecError",
    "SummarySpec",
    "check_formats",
    "effective_spec",
    "model_suggestions",
    "parse",
    "recommended_images",
    "resolve_batch_cancel",
    "resolve_batch_check",
    "resolve_candidates",
    "resolve_drop",
    "resolve_render",
    "resolve_spec",
    "schemas_dir_option",
    "spec_from_effective",
    "to_argv",
    "transcription_format_of",
    "with_transcription_format",
]

TRANSCRIPTION_FORMATS = ("md", "txt")
RENDER_FORMATS = ("transcription-md", "transcription-txt", "summary-md", "summary-docx")
OUTPUT_FORMATS = RENDER_FORMATS
SUMMARY_FORMATS = ("summary-md", "summary-docx")
DEFAULT_FORMATS = ("transcription-md", *SUMMARY_FORMATS)
TRANSCRIPTION_PREFIX = "transcription-"
PHASES = ("transcription", "summary")
REDO_KINDS = ("summary", "page")
"""What ``--redo`` makes again: the summary alone, or the reading as well."""

EXTENSION_COMMANDS: frozenset[tuple[str, ...]] = frozenset(
    {("run",), ("batch", "check"), ("batch", "cancel"), ("ui",)}
)
"""The commands that call providers and so take the extension's arguments
(``ext.register_args``); ``render``, ``candidates`` and ``drop`` do not."""

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_REASONING_EFFORT = "xhigh"
DEFAULT_VERBOSITY = {"transcription": "high", "summary": "low"}
DEFAULT_TEMPERATURE = 1.0
DEFAULT_SERVICE_TIER = "default"
DEFAULT_CONCURRENCY = 16

CONTEXT_AUTO = "auto"
CONTEXT_NONE = "none"

MODEL_SUGGESTIONS: Mapping[str, tuple[str, ...]] = {
    "openai": (
        DEFAULT_MODEL,
        "gpt-6-sol",
        "gpt-6-astra",
        "gpt-6.1-terra",
        "gpt-6.1-sol",
        "gpt-6.2-sol",
        "gpt-6.2-astra",
        "gpt-6.3-astra",
        "gpt-5.6-luna",
        "gpt-5.6-terra",
        "gpt-5.6-sol",
        "gpt-5.5",
    ),
    "anthropic": (
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-haiku-5-5",
        "claude-fable-5-2",
    ),
    "google": (
        "gemini-helium",
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ),
    "openrouter": (
        "openai/gpt-6-luna",
        "anthropic/claude-sonnet-5.6",
        "google/gemini-helium",
        "qwen/qwen3.8-flash",
        "mistralai/mistral-large-4-0",
    ),
}


class SpecError(ValueError):
    """The options do not form a valid run specification."""


@dataclass(frozen=True)
class InputSpec:
    """The input path, the selection of discovered items and of their pages.

    ``select`` is a selection expression, ``files`` names items exactly and
    ``all`` takes every item; at most one of them is set. ``pages`` is a page
    range (:func:`~autoexcerpter.common.selection.parse_page_range`) applied
    to every selected item; None takes every page. ``recursive`` searches
    every level of a folder input; without it the folder gives its PDFs and
    the image folders that are the folder or one of its subfolders.
    """

    path: Path
    select: str | None
    all: bool
    files: tuple[str, ...] = ()
    pages: str | None = None
    recursive: bool = False


@dataclass(frozen=True)
class OutputSpec:
    """Where and what to write; ``directory`` None means beside the input.

    ``formats`` names the rendered files (:data:`OUTPUT_FORMATS`): exactly
    one transcription format and the summary formats. The transcription
    file and the database are always written.
    """

    directory: Path | None
    formats: tuple[str, ...]

    @property
    def transcription_format(self) -> str:
        """The transcription file's extension, ``md`` or ``txt``."""
        return transcription_format_of(self.formats) or "md"

    @property
    def summary_formats(self) -> tuple[str, ...]:
        """The summary formats among ``formats``."""
        return tuple(name for name in self.formats if name in SUMMARY_FORMATS)


def transcription_format_of(formats: Sequence[str]) -> str | None:
    """Return ``md`` or ``txt`` from the transcription format in *formats*."""
    for name in formats:
        if name.startswith(TRANSCRIPTION_PREFIX):
            return name.removeprefix(TRANSCRIPTION_PREFIX)
    return None


def with_transcription_format(
    formats: Sequence[str], extension: str | None
) -> tuple[str, ...]:
    """Return *formats* with exactly one transcription format.

    *extension* (``md`` or ``txt``) replaces the transcription format of
    *formats*; None keeps it, and a list without one takes ``md``.

    Raises:
        SpecError: *formats* names both transcription formats.
    """
    given = [name for name in formats if name.startswith(TRANSCRIPTION_PREFIX)]
    if len(given) > 1:
        raise SpecError(
            "--formats takes one transcription format: transcription-md or "
            "transcription-txt"
        )
    if extension is None:
        extension = transcription_format_of(given) or "md"
    if extension not in TRANSCRIPTION_FORMATS:
        raise SpecError(f"transcription format {extension!r} is not one of md, txt")
    wanted = {TRANSCRIPTION_PREFIX + extension} | {
        name for name in formats if name in SUMMARY_FORMATS
    }
    return tuple(name for name in OUTPUT_FORMATS if name in wanted)


@dataclass(frozen=True)
class SummarySpec:
    """Control summary generation, verification and context.

    ``context`` None uses the item's file or folder sidecar, :data:`CONTEXT_NONE`
    disables context, and text or a path to a text file overrides the
    sidecars. ``fallback_context`` (text or a path) applies to items without
    a sidecar. With ``verify`` the summary model checks each draft bullet
    against the page transcription before the page is stored.
    """

    enabled: bool
    context: str | None
    fallback_context: str | None
    verify: bool = False


@dataclass(frozen=True)
class CitationSpec:
    """Collection of page citations and OpenAlex enrichment."""

    openalex: bool
    enabled: bool = True


@dataclass(frozen=True)
class ModelSpec:
    """The model of one phase.

    ``provider`` is a provider name once resolved, and ``model`` carries no
    ``provider:`` prefix. ``endpoint`` names a custom endpoint from the
    settings. ``max_output_tokens`` None takes the model's output limit;
    ``top_p`` None is not sent. ``response_format`` None means schema when the
    model supports it, else json. ``openrouter_provider`` names the one
    provider that serves the OpenRouter requests (None: OpenRouter's routing).
    The penalties, ``top_k``, ``min_p`` and ``repetition_penalty`` None are
    not sent.
    """

    provider: str
    model: str
    endpoint: str | None
    reasoning_effort: str
    verbosity: str
    max_output_tokens: int | None
    temperature: float
    top_p: float | None
    service_tier: str
    response_format: str | None
    openrouter_provider: str | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None


@dataclass(frozen=True)
class ImageSpec:
    """Page image settings; None takes the provider's recommended value."""

    dpi: Dpi | None = None
    detail: str | None = None
    format: str | None = None
    jpeg_quality: int | None = None
    grayscale: bool | None = None

    def over(self, base: ImageSpec) -> ImageSpec:
        """Return these values with unset fields taken from ``base``."""
        return ImageSpec(
            *(
                getattr(self, f.name)
                if getattr(self, f.name) is not None
                else getattr(base, f.name)
                for f in fields(self)
            )
        )


@dataclass(frozen=True)
class RunControl:
    """Resume, concurrency, batch and agent-contract switches.

    ``batch`` submits the model calls to the providers' batch APIs instead
    of calling the models directly. ``concurrency`` bounds the requests in
    flight over the whole run; ``open_items`` is the number of items that
    share them at once. ``redo`` (:data:`REDO_KINDS`) makes candidates for the
    selected pages of stored items instead of processing the items.
    """

    force: bool
    retranscribe: bool
    concurrency: int
    dry_run: bool
    json: bool
    batch: bool = False
    open_items: int = 1
    redo: str | None = None


@dataclass(frozen=True)
class RunSpec:
    """Everything one run needs besides the machine settings."""

    input: InputSpec
    output: OutputSpec
    summary: SummarySpec
    citations: CitationSpec
    transcription_model: ModelSpec
    summary_model: ModelSpec
    images: ImageSpec
    run: RunControl

    def model(self, phase: str) -> ModelSpec:
        """Return the model of ``phase`` (transcription or summary)."""
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}")
        spec: ModelSpec = getattr(self, f"{phase}_model")
        return spec


IMAGE_PRESETS = ImagePresets(
    families=FAMILY_PRESETS,
    detail=DetailRules(
        filter_overrides=False,
        openrouter_openai_detail=False,
        checks={
            "openai": DetailCheck(
                kept=frozenset({"low", "high", "auto"}),
                original=True,
                unsupported_original="high",
                fallback="auto",
                without_detail="auto",
                source="request",
            ),
            "openrouter": DetailCheck(
                kept=frozenset({"low", "high", "auto", "original"}),
                model_types=frozenset({"openai"}),
            ),
        },
        other=DetailCheck(
            kept=frozenset({"low", "high", "auto"}),
            model_types=frozenset({"openai", "custom"}),
        ),
    ),
    resampling="bilinear",
)
"""The image presets of each model family: the values the wizard recommends
and the request sections of ``imaging.settings``. Every family's pages go
in colour at JPEG quality 95. A run's detail is written
into the section as given. OpenAI pages follow the request's ``image_size``
option: low, high and auto stay, original stays where the model takes it and
becomes high elsewhere, and any other detail, or a model without image
detail, gives auto. OpenRouter models of the OpenAI family keep low, high,
auto and original, other providers' OpenAI and custom sections low, high and
auto; anything else becomes high."""

_RECOMMENDED_IMAGES: Mapping[str, ImageSpec] = {
    family: ImageSpec(**asdict(preset.recommended))
    for family, preset in IMAGE_PRESETS.families.items()
}


def recommended_images(family: str) -> ImageSpec:
    """Return the recommended image settings of a model family.

    ``family`` is openai, anthropic, google or custom; OpenRouter models use
    the family of the underlying model, unknown families the custom values.
    """
    return _RECOMMENDED_IMAGES.get(family, _RECOMMENDED_IMAGES["custom"])


def model_suggestions(provider: str | None = None) -> tuple[str, ...]:
    """Return suggested model names of *provider*, or of every provider.

    Suggestions are not enforced; a custom endpoint has none.
    """
    if provider is None:
        names = (name for names in MODEL_SUGGESTIONS.values() for name in names)
        return tuple(dict.fromkeys(names))
    return MODEL_SUGGESTIONS.get(provider, ())


def _context(value: str) -> str | None:
    keyword = value.strip().lower()
    if keyword == CONTEXT_AUTO:
        return None
    if keyword == CONTEXT_NONE:
        return CONTEXT_NONE
    return nonempty_text(value)


def _pages(value: str) -> str:
    parse_page_range(value)
    return value.strip()


def _fallback_context(value: str) -> str | None:
    if value.strip().lower() == CONTEXT_NONE:
        return None
    return nonempty_text(value)


def _folder(value: str) -> Path:
    """Return the absolute path of an existing folder."""
    path = Path(nonempty_text(value)).expanduser()
    if not path.is_dir():
        raise ValueError(f"not a folder: {value}")
    return path.resolve()


def schemas_dir_option() -> Option:
    """Return ``--schemas-dir DIR``; it fills the settings, not the spec."""
    return Option(
        "schemas_dir",
        "--schemas-dir",
        (
            "folder whose transcription_schema.json or summary_schema.json "
            "replaces the packaged schema, searched before the settings' "
            "schemas_dirs; repeatable"
        ),
        group="run",
        kind=Kind.LIST,
        type=_folder,
        metavar="DIR",
        default=(),
        settable=False,
    )


def _model_options() -> list[Option]:
    """Return the unprefixed model options and the per-phase copies."""
    return [
        *model_options(
            providers=PROVIDERS,
            suggestions=model_suggestions,
            defaults={
                "model": DEFAULT_MODEL,
                "reasoning_effort": DEFAULT_REASONING_EFFORT,
                "temperature": DEFAULT_TEMPERATURE,
                "service_tier": DEFAULT_SERVICE_TIER,
            },
            response_formats=RESPONSE_FORMATS,
            phases=PHASES,
            phase_defaults={
                phase: {"verbosity": DEFAULT_VERBOSITY[phase]} for phase in PHASES
            },
        ),
        *openrouter_provider_options(phases=PHASES),
    ]


def _build_table() -> OptionTable:
    options = [
        Option(
            "input",
            "--input",
            "PDF file, image folder, or folder of PDFs and image folders",
            group="input",
            type=Path,
            metavar="PATH",
            target="input.path",
        ),
        Option(
            "recursive",
            "--recursive",
            "search the subfolders of the input folder",
            group="input",
            kind=Kind.SWITCH,
            default=False,
            target="input.recursive",
        ),
        Option(
            "select",
            "--select",
            "select items by number (1,3), range (1-5) or name search",
            group="input",
            type=nonempty_text,
            metavar="EXPR",
            exclusive="selection",
            target="input.select",
        ),
        Option(
            "files",
            "--files",
            "comma-separated item paths relative to the input folder",
            group="input",
            kind=Kind.LIST,
            type=nonempty_text,
            metavar="LIST",
            default=(),
            exclusive="selection",
            target="input.files",
            settable=False,
        ),
        Option(
            "all",
            "--all",
            "process every discovered item",
            group="input",
            kind=Kind.FLAG,
            default=False,
            exclusive="selection",
            target="input.all",
        ),
        Option(
            "pages",
            "--pages",
            "pages or images: 5, first:5, last:5, 3-7, 3-, -7 or 1,3,5-8",
            group="input",
            type=_pages,
            metavar="RANGE",
            default_help="all",
            target="input.pages",
            settable=False,
        ),
        *output_options(),
        Option(
            "formats",
            "--formats",
            (
                "comma-separated output formats, at most one transcription "
                "format (transcription-md when none is given)"
            ),
            group="output",
            kind=Kind.LIST,
            choices=OUTPUT_FORMATS,
            default=DEFAULT_FORMATS,
            metavar="LIST",
            target="output.formats",
        ),
        Option(
            "summarize",
            "--summarize",
            "summarize after transcribing",
            group="summary",
            kind=Kind.SWITCH,
            default=True,
            target="summary.enabled",
        ),
        Option(
            "verify_summary",
            "--verify-summary",
            "check summary bullets against the transcription in a second pass",
            group="summary",
            kind=Kind.SWITCH,
            default=False,
            target="summary.verify",
        ),
        Option(
            "context",
            "--context",
            (
                "summary context: topics as text or a path to a text file "
                "(overrides sidecars), auto (the item's file or folder sidecar) "
                "or none (no context)"
            ),
            group="summary",
            type=_context,
            metavar="TEXT|PATH|auto|none",
            default_help=CONTEXT_AUTO,
            target="summary.context",
        ),
        Option(
            "fallback_context",
            "--fallback-context",
            (
                "summary context for items without a sidecar under --context "
                "auto: topics as text, a path to a text file, or none"
            ),
            group="summary",
            type=_fallback_context,
            metavar="TEXT|PATH|none",
            default_help=CONTEXT_NONE,
            target="summary.fallback_context",
        ),
        Option(
            "citations",
            "--citations",
            "collect page citations and build the SQLite index",
            group="citations",
            kind=Kind.SWITCH,
            default=True,
            target="citations.enabled",
        ),
        Option(
            "openalex",
            "--openalex",
            "enrich citations with OpenAlex metadata",
            group="citations",
            kind=Kind.SWITCH,
            default=True,
            target="citations.openalex",
        ),
        *_model_options(),
        *image_options(),
        force_option(
            "reprocess items whose outputs exist (resume is the default): every "
            "stored page of the item is reset, also outside --pages"
        ),
        Option(
            "retranscribe",
            "--retranscribe",
            (
                "transcribe a partial, transcription-only or refused item again "
                "instead of reusing stored transcriptions; a complete item is "
                "skipped (--force redoes it); with --pages only those of the "
                "selected pages, under the stored image settings"
            ),
            group="run",
            kind=Kind.FLAG,
            default=False,
            target="run.retranscribe",
            settable=False,
        ),
        Option(
            "redo",
            "--redo",
            (
                "make the --pages of stored items again as candidates beside the "
                "stored pages: summary (from the stored transcription) or page "
                "(read the page again, then summarize it); the candidates command "
                "accepts them"
            ),
            group="run",
            choices=REDO_KINDS,
            target="run.redo",
            settable=False,
        ),
        concurrency_option(DEFAULT_CONCURRENCY),
        Option(
            "open_items",
            "--open-items",
            (
                "items open at once, sharing the --concurrency requests; "
                "no effect with --batch or on a single item"
            ),
            group="run",
            type=positive_int,
            metavar="N",
            default=1,
            target="run.open_items",
        ),
        batch_option("submit the pages and summaries to the providers' batch APIs"),
        dry_run_option("run.dry_run"),
        json_option("run.json"),
        schemas_dir_option(),
        settings_option(),
    ]
    titles = {
        "input": "input",
        "output": "output",
        "summary": "summary",
        "citations": "citations",
        "model": "model (both phases)",
        "transcription model": "transcription model",
        "summary model": "summary model",
        "images": "images",
        "run": "run control",
    }
    return OptionTable(options, group_titles=titles)


OPTIONS = _build_table()


RENDER_OPTIONS = OptionTable(
    [
        *render_options(
            input_help="output folder or autoexcerpter.sqlite to render",
            formats=RENDER_FORMATS,
            dry_run_help=DRY_RUN_HELP,
            json_help=JSON_HELP,
        ),
        settings_option(target="settings"),
    ],
    group_titles={"input": "input", "output": "output", "run": "run control"},
)


@dataclass(frozen=True)
class RenderSpec:
    """The options of ``render``; ``formats`` None renders the registered ones.

    ``settings`` names the settings file (its ``logs_dir``); render makes no
    model call.
    """

    input: Path
    formats: tuple[str, ...] | None = None
    force: bool = False
    dry_run: bool = False
    json: bool = False
    settings: Path | None = None


def resolve_render(flags: Mapping[str, Any]) -> RenderSpec:
    """Resolve render options; no option takes a settings default.

    Raises:
        SpecError: An unknown option or an empty ``--formats``.
    """
    unknown = set(flags) - set(RENDER_OPTIONS.names)
    if unknown:
        raise SpecError(f"unknown options: {', '.join(sorted(unknown))}")
    values, _ = RENDER_OPTIONS.by_targets(RENDER_OPTIONS.resolve(flags, None))
    if values["formats"] == ():
        raise SpecError("--formats needs at least one format")
    return RenderSpec(**values)


DROP_OPTIONS = OptionTable(
    [
        Option(
            "input",
            "--input",
            "output folder holding autoexcerpter.sqlite, or the database itself",
            group="input",
            type=Path,
            metavar="PATH",
            target="input",
            settable=False,
        ),
        Option(
            "select",
            "--select",
            "select stored documents by number (1,3), range (1-5) or name search",
            group="input",
            type=nonempty_text,
            metavar="EXPR",
            exclusive="selection",
            target="select",
            settable=False,
        ),
        Option(
            "files",
            "--files",
            "comma-separated document names or input file names",
            group="input",
            kind=Kind.LIST,
            type=nonempty_text,
            metavar="LIST",
            default=(),
            exclusive="selection",
            target="files",
            settable=False,
        ),
        Option(
            "all",
            "--all",
            "drop every stored document",
            group="input",
            kind=Kind.FLAG,
            default=False,
            exclusive="selection",
            target="all",
            settable=False,
        ),
        settings_option(target="settings"),
        dry_run_option("dry_run", "report what would be dropped; change nothing"),
        json_option("json"),
    ],
    group_titles={"input": "input", "run": "run control"},
)


@dataclass(frozen=True)
class DropSpec:
    """The options of ``drop``: the store and exactly one selection."""

    input: Path
    select: str | None = None
    files: tuple[str, ...] = ()
    all: bool = False
    settings: Path | None = None
    dry_run: bool = False
    json: bool = False


def resolve_drop(flags: Mapping[str, Any]) -> DropSpec:
    """Resolve drop options; no option takes a settings default.

    Raises:
        SpecError: An unknown option, no input path, or not exactly one of
            ``--select``, ``--files`` and ``--all``.
    """
    unknown = set(flags) - set(DROP_OPTIONS.names)
    if unknown:
        raise SpecError(f"unknown options: {', '.join(sorted(unknown))}")
    values, _ = DROP_OPTIONS.by_targets(DROP_OPTIONS.resolve(flags, None))
    if values["input"] is None:
        raise SpecError("an input path is required (--input PATH)")
    spec = DropSpec(**values)
    if sum((spec.select is not None, bool(spec.files), spec.all)) != 1:
        raise SpecError("give exactly one of --select, --files and --all")
    return spec


CANDIDATES_OPTIONS = OptionTable(
    [
        *(DROP_OPTIONS[name] for name in ("input", "select", "files")),
        Option(
            "all",
            "--all",
            "take every stored document",
            group="input",
            kind=Kind.FLAG,
            default=False,
            exclusive="selection",
            target="all",
            settable=False,
        ),
        Option(
            "pages",
            "--pages",
            "pages of the selected documents: 3-7, 3-, -7, 68-68 or 1,3,5-8",
            group="input",
            type=_pages,
            metavar="RANGE",
            target="pages",
            settable=False,
        ),
        *(
            Option(
                name,
                f"--{name}",
                text,
                group="action",
                kind=Kind.FLAG,
                default=False,
                exclusive="action",
                target=name,
                settable=False,
            )
            for name, text in (
                ("accept", "put the open candidates in place of the stored pages"),
                ("reject", "close the open candidates; the stored pages stay"),
                ("restore", "put back the pages that the last acceptance replaced"),
            )
        ),
        Option(
            "force",
            "--force",
            "also replace rendered files that were changed outside the tool",
            group="run",
            kind=Kind.FLAG,
            default=False,
            target="force",
            settable=False,
        ),
        settings_option(target="settings"),
        dry_run_option("dry_run", "report what the action would do; change nothing"),
        json_option("json"),
    ],
    group_titles={"input": "input", "action": "action", "run": "run control"},
)


@dataclass(frozen=True)
class CandidatesSpec:
    """The options of ``candidates``: the store, the pages and one action.

    Without an action the command lists the candidates.
    """

    input: Path
    select: str | None = None
    files: tuple[str, ...] = ()
    all: bool = False
    pages: str | None = None
    accept: bool = False
    reject: bool = False
    restore: bool = False
    force: bool = False
    settings: Path | None = None
    dry_run: bool = False
    json: bool = False

    @property
    def action(self) -> str | None:
        """The action given: accept, reject or restore; None lists."""
        actions = ("accept", "reject", "restore")
        return next((name for name in actions if getattr(self, name)), None)


def resolve_candidates(flags: Mapping[str, Any]) -> CandidatesSpec:
    """Resolve candidates options; no option takes a settings default.

    Raises:
        SpecError: An unknown option, no input path, not exactly one of
            ``--select``, ``--files`` and ``--all``, more than one action, an
            action without ``--pages``, or a bare number as ``--pages``.
    """
    unknown = set(flags) - set(CANDIDATES_OPTIONS.names)
    if unknown:
        raise SpecError(f"unknown options: {', '.join(sorted(unknown))}")
    values, _ = CANDIDATES_OPTIONS.by_targets(CANDIDATES_OPTIONS.resolve(flags, None))
    if values["input"] is None:
        raise SpecError("an input path is required (--input PATH)")
    spec = CandidatesSpec(**values)
    if sum((spec.select is not None, bool(spec.files), spec.all)) != 1:
        raise SpecError("give exactly one of --select, --files and --all")
    if spec.accept + spec.reject + spec.restore > 1:
        raise SpecError("give at most one of --accept, --reject and --restore")
    if spec.action and spec.pages is None:
        raise SpecError(f"--{spec.action} needs --pages")
    _check_exact_pages(spec.pages)
    return spec


def _check_exact_pages(pages: str | None) -> None:
    """Refuse a bare number, which ``run --pages`` reads as the first N pages.

    Raises:
        SpecError: *pages* is a number alone.
    """
    if pages is not None and pages.isdigit():
        raise SpecError(
            f"--pages {pages} would mean the first {pages} page(s); write "
            f"{pages}-{pages} for page {pages} or first:{pages} for the first ones"
        )


_BATCH_TITLES = {"batch": "batches", "run": "run control"}

WAIT_HOURS = 98.0
"""Default ``--wait-hours``: a check waits for two batch rounds in sequence,
the transcriptions and then the summaries, each up to the longest provider
batch window (Gemini, 48 hours)."""

BATCH_CHECK_OPTIONS = OptionTable(
    [
        check_input_option(),
        batch_ids_option("comma-separated batch IDs to check; default every batch"),
        adopt_option(),
        abandon_option(
            "give up an unresolved submission or a submitted one whose results "
            "are lost: its upload is deleted, its pages return to pending and "
            "its documents wait for a run"
        ),
        *wait_options(group="batch", default_hours=WAIT_HOURS),
        Option(
            "formats",
            "--formats",
            (
                "comma-separated formats of the finished documents, replacing "
                "those of the submitting run (whose transcription format stays "
                "when none is given)"
            ),
            group="output",
            kind=Kind.LIST,
            choices=OUTPUT_FORMATS,
            metavar="LIST",
            default_help="the formats of the submitting run",
            target="formats",
            settable=False,
        ),
        json_option("json"),
        schemas_dir_option(),
        settings_option(target="settings"),
    ],
    group_titles={**_BATCH_TITLES, "output": "output"},
)

BATCH_CANCEL_OPTIONS = OptionTable(
    batch_cancel_options(settings_target="settings"),
    group_titles=_BATCH_TITLES,
)


@dataclass(frozen=True)
class BatchCheckSpec:
    """Check and finalize the batch submissions found below ``directory``.

    ``adopt`` names a provider batch to record for an unresolved submission;
    ``abandon`` names an unresolved or submitted submission whose pages
    return to pending.
    With ``wait`` the check repeats every ``poll_minutes`` until no batch
    work is pending; no check starts after ``wait_hours``. ``formats``, when
    given, replaces the formats of the submitting run (see
    :func:`check_formats`).
    """

    directory: Path
    batch_ids: tuple[str, ...] = ()
    adopt: str | None = None
    abandon: str | None = None
    wait: bool = False
    poll_minutes: float = DEFAULT_POLL_MINUTES
    wait_hours: float = WAIT_HOURS
    formats: tuple[str, ...] | None = None
    json: bool = False
    settings: Path | None = None


def check_formats(
    override: Sequence[str] | None, stored: Sequence[str]
) -> tuple[str, ...]:
    """Return the formats ``batch check`` renders a document in.

    *override* is ``batch check --formats`` (None: *stored*, the formats of
    the submitting run); an override without a transcription format keeps
    the stored one.
    """
    if override is None:
        return tuple(stored)
    keep = None
    if transcription_format_of(override) is None:
        keep = transcription_format_of(stored)
    return with_transcription_format(override, keep)


@dataclass(frozen=True)
class BatchCancelSpec:
    """Hold the options of ``batch cancel``.

    The command cancels the named batches, every unfinished batch with
    ``all``, or the open submissions of the databases below ``directory``.
    """

    batch_ids: tuple[str, ...] = ()
    all: bool = False
    directory: Path | None = None
    json: bool = False
    settings: Path | None = None


type CommandSpec = RunSpec | BatchCheckSpec | BatchCancelSpec
"""The specs the extension's startup receives."""


def resolve_batch_check(flags: Mapping[str, Any]) -> BatchCheckSpec:
    """Resolve batch check options; no option takes a settings default.

    Raises:
        SpecError: An unknown option, ``--adopt`` with ``--abandon``, or
            ``--poll-minutes`` or ``--wait-hours`` without ``--wait``.
    """
    unknown = set(flags) - set(BATCH_CHECK_OPTIONS.names)
    if unknown:
        raise SpecError(f"unknown options: {', '.join(sorted(unknown))}")
    if flags.get("adopt") and flags.get("abandon"):
        raise SpecError("--adopt and --abandon exclude each other")
    if not flags.get("wait"):
        for name in ("poll_minutes", "wait_hours"):
            if name in flags:
                flag = BATCH_CHECK_OPTIONS[name].flag
                raise SpecError(f"{flag} needs --wait")
    resolved = BATCH_CHECK_OPTIONS.resolve(flags, None)
    values, _ = BATCH_CHECK_OPTIONS.by_targets(resolved)
    formats = values["formats"]
    if formats is not None:
        if not formats:
            raise SpecError("--formats needs at least one format")
        with_transcription_format(formats, None)
    return BatchCheckSpec(**values)


def resolve_batch_cancel(flags: Mapping[str, Any]) -> BatchCancelSpec:
    """Resolve batch cancel options; exactly one target is required.

    Raises:
        SpecError: An unknown option, or not exactly one of ``--batch-ids``,
            ``--all`` and ``--input``.
    """
    unknown = set(flags) - set(BATCH_CANCEL_OPTIONS.names)
    if unknown:
        raise SpecError(f"unknown options: {', '.join(sorted(unknown))}")
    values, _ = BATCH_CANCEL_OPTIONS.by_targets(
        BATCH_CANCEL_OPTIONS.resolve(flags, None)
    )
    spec = BatchCancelSpec(**values)
    targets = sum((bool(spec.batch_ids), spec.all, spec.directory is not None))
    if targets != 1:
        raise SpecError("give exactly one of --batch-ids, --all and --input")
    return spec


@dataclass(frozen=True)
class Resolution:
    """The effective spec and the source of each field (dotted path)."""

    spec: RunSpec
    sources: Mapping[str, Source]


def effective_spec(
    spec: RunSpec, sources: Mapping[str, Source] | None = None
) -> dict[str, dict[str, Any]]:
    """Return every field of *spec* (dotted path) with its value and source.

    Values are JSON values; fields missing from *sources* were given by the
    caller and count as flags.
    """
    known = sources or {}
    return {
        path: {
            "value": _jsonable(value),
            "source": known.get(path, Source.FLAG).value,
        }
        for path, value in _flatten(spec).items()
    }


_PATH_FIELDS = frozenset({"input.path", "output.directory"})


def spec_from_effective(stored: Mapping[str, Any]) -> RunSpec:
    """Return the :class:`RunSpec` that :func:`effective_spec` recorded.

    *stored* maps dotted field paths to ``{"value": ..., "source": ...}``,
    as the store keeps a run's spec; lists become tuples and the path fields
    paths. A field the stored spec lacks takes its dataclass default.

    Raises:
        SpecError: A field without a default is missing or a value is invalid.
    """
    values: dict[str, Any] = {}
    for path, entry in stored.items():
        value = entry.get("value") if isinstance(entry, Mapping) else entry
        if path in _PATH_FIELDS and isinstance(value, str):
            value = Path(value)
        elif isinstance(value, list):
            value = tuple(value)
        values[path] = value
    try:
        return RunSpec(
            input=InputSpec(**_part(values, "input")),
            output=OutputSpec(**_part(values, "output")),
            summary=SummarySpec(**_part(values, "summary")),
            citations=CitationSpec(**_part(values, "citations")),
            transcription_model=ModelSpec(**_part(values, "transcription_model")),
            summary_model=ModelSpec(**_part(values, "summary_model")),
            images=ImageSpec(**_part(values, "images")),
            run=RunControl(**_part(values, "run")),
        )
    except TypeError as exc:
        raise SpecError(f"the stored run spec is incomplete: {exc}") from exc


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    return value


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        path = f"{prefix}{f.name}"
        if is_dataclass(value):
            flat.update(_flatten(value, path + "."))
        else:
            flat[path] = value
    return flat


def _resolve_endpoint(resolved: dict[str, Resolved], phase: str) -> None:
    """Make a named endpoint imply provider custom, by precedence."""
    provider = resolved[f"{phase}_provider"]
    endpoint = resolved[f"{phase}_endpoint"]
    if endpoint.value is not None and provider.value != "custom":
        if endpoint.source.rank >= provider.source.rank:
            resolved[f"{phase}_provider"] = Resolved("custom", endpoint.source)
        else:
            resolved[f"{phase}_endpoint"] = Resolved(None, provider.source)


def _resolve_provider(resolved: dict[str, Resolved], phase: str) -> None:
    """Settle the provider from the model name and strip a provider prefix.

    An unset provider is inferred and takes the model's source. A provider
    set below the model's level yields to the provider the name implies; a
    prefix contradicting a provider set at the model's level or above, or a
    custom provider, is an error.
    """
    provider = resolved[f"{phase}_provider"]
    model = resolved[f"{phase}_model"]
    prefixed, name = split_provider_prefix(model.value)
    if prefixed is not None:
        resolved[f"{phase}_model"] = Resolved(name, model.source)
    if provider.value is None:
        inferred = prefixed or infer_provider(name)
        resolved[f"{phase}_provider"] = Resolved(inferred, model.source)
    elif prefixed is not None and prefixed != provider.value:
        if provider.value == "custom" or provider.source.rank >= model.source.rank:
            raise SpecError(
                f"{phase} model {model.value!r} names provider {prefixed}, "
                f"but the provider is {provider.value}"
            )
        resolved[f"{phase}_provider"] = Resolved(prefixed, model.source)
    elif provider.value != "custom" and provider.source.rank < model.source.rank:
        implied = implied_provider(name)
        if implied is not None and implied != provider.value:
            resolved[f"{phase}_provider"] = Resolved(implied, model.source)
    if (
        resolved[f"{phase}_provider"].value == "custom"
        and resolved[f"{phase}_endpoint"].value is None
    ):
        raise SpecError(
            f"{phase} provider custom needs --endpoint NAME (or "
            f"--{phase}-endpoint) naming an endpoint from the settings"
        )


def resolve_spec(
    flags: Mapping[str, Any], defaults: Mapping[str, Any] | None = None
) -> Resolution:
    """Resolve option values into a spec: flag, settings default, code default.

    ``flags`` are converted values keyed by option name, as returned by
    ``OPTIONS.parse``; ``defaults`` is a checked settings defaults block.
    The resolved formats get exactly one transcription format, ``md`` when
    they name none.

    Raises:
        SpecError: No input path, a custom provider without an endpoint, a
            model prefix that contradicts the provider, two transcription
            formats, or ``--redo`` without ``--pages`` or with an option it
            excludes.
    """
    unknown = set(flags) - set(OPTIONS.names)
    if unknown:
        raise SpecError(f"unknown options: {', '.join(sorted(unknown))}")
    resolved = OPTIONS.resolve(flags, defaults or {})
    for phase in PHASES:
        _resolve_endpoint(resolved, phase)
        _resolve_provider(resolved, phase)
    formats = resolved["formats"]
    resolved["formats"] = Resolved(
        with_transcription_format(tuple(formats.value), None), formats.source
    )
    values, sources = OPTIONS.by_targets(resolved)
    if values["input.path"] is None:
        raise SpecError("an input path is required (--input PATH)")
    spec = RunSpec(
        input=InputSpec(**_part(values, "input")),
        output=OutputSpec(**_part(values, "output")),
        summary=SummarySpec(**_part(values, "summary")),
        citations=CitationSpec(**_part(values, "citations")),
        transcription_model=ModelSpec(**_part(values, "transcription_model")),
        summary_model=ModelSpec(**_part(values, "summary_model")),
        images=ImageSpec(**_part(values, "images")),
        run=RunControl(**_part(values, "run")),
    )
    _check_redo(spec)
    return Resolution(spec, sources)


def _check_redo(spec: RunSpec) -> None:
    """Refuse the options that ``--redo`` cannot serve.

    Raises:
        SpecError: ``--redo`` without exact pages or with an excluded option.
    """
    if spec.run.redo is None:
        return
    if spec.input.pages is None:
        raise SpecError("--redo needs --pages")
    _check_exact_pages(spec.input.pages)
    excluded = {
        "--force": spec.run.force,
        "--retranscribe": spec.run.retranscribe,
        "--batch": spec.run.batch,
        "--no-summarize": not spec.summary.enabled,
    }
    given = [flag for flag, value in excluded.items() if value]
    if given:
        raise SpecError(f"--redo excludes {', '.join(given)}")


def _part(values: Mapping[str, Any], name: str) -> dict[str, Any]:
    prefix = name + "."
    return {
        key.removeprefix(prefix): value
        for key, value in values.items()
        if key.startswith(prefix)
    }


def parse(argv: Sequence[str], defaults: Mapping[str, Any] | None = None) -> RunSpec:
    """Parse run arguments into a spec; argparse exits with status 2 on errors."""
    return resolve_spec(OPTIONS.parse(argv), defaults).spec


_UNSET = object()

# Unset values with a spelling; other options cannot be reset to None.
_UNSET_SPELLINGS = {"context": CONTEXT_AUTO, "fallback_context": CONTEXT_NONE}


def _settings_value(option: Option, defaults: Mapping[str, Any]) -> Any:
    """Return what the settings defaults give *option*, or ``_UNSET``."""
    name: str | None = option.name
    while name is not None:
        if name in defaults:
            return defaults[name]
        name = OPTIONS[name].fallback
    return _UNSET


def _spell(given: dict[str, Any], option: Option, value: Any) -> None:
    """Add *option* with *value* to *given*, or raise when it has no spelling."""
    if option.name == "output" and value is None:
        given["beside_input"] = True
    elif option.name in _UNSET_SPELLINGS or (
        value is not None and (option.kind is not Kind.FLAG or value)
    ):
        given[option.name] = value
    else:
        raise SpecError(
            f"the settings default of {option.name} cannot be undone on the "
            f"command line: {option.flag} has no spelling for {value!r}"
        )


def _alternative_given(option: Option, given: Mapping[str, Any]) -> bool:
    """Whether an alternative of *option* is given, which resets *option*."""
    return option.exclusive is not None and any(
        other.exclusive == option.exclusive and other.name in given for other in OPTIONS
    )


def _provider_holds(
    spec: RunSpec, given: Mapping[str, Any], defaults: Mapping[str, Any], phase: str
) -> bool:
    """Whether *phase* keeps its provider and endpoint without a provider flag."""
    trial = dict(given)
    for other in PHASES:
        if other != phase:
            trial[f"{other}_provider"] = spec.model(other).provider
    try:
        resolved = resolve_spec(trial, defaults).spec.model(phase)
    except SpecError:
        return False
    model = spec.model(phase)
    return (resolved.provider, resolved.endpoint) == (model.provider, model.endpoint)


def to_argv(spec: RunSpec, defaults: Mapping[str, Any] | None = None) -> list[str]:
    """Return arguments that reproduce ``spec`` with and without ``defaults``.

    ``defaults`` is a checked settings defaults block. Every value that
    differs from its code default is spelled out, and so is every value the
    defaults would change; a provider the model name implies is omitted
    unless the defaults would change it. A model value equal in both phases
    uses the unprefixed flag.

    Raises:
        SpecError: The defaults change a value that has no spelling, such
            as an unset ``--top-p``.
    """
    settings_defaults = dict(defaults or {})
    flat = _flatten(spec)
    targeted = [
        option
        for option in OPTIONS
        if option.target is not None and not option.target.endswith(".provider")
    ]
    given: dict[str, Any] = {}
    _spell_code_changes(given, targeted, flat)
    _spell_settings_changes(given, targeted, flat, settings_defaults)
    _spell_providers(given, spec, settings_defaults)
    _merge_phases(given, flat)
    for name, keyword in _UNSET_SPELLINGS.items():
        if name in given and given[name] is None:
            given[name] = keyword
    return OPTIONS.to_argv(given)


def _spell_code_changes(
    given: dict[str, Any], targeted: Sequence[Option], flat: Mapping[str, Any]
) -> None:
    """Spell the input and every value that differs from its code default."""
    for option in targeted:
        value = flat[option.target or ""]
        if option.target == "input.path" or value != option.default:
            _spell(given, option, value)


def _spell_settings_changes(
    given: dict[str, Any],
    targeted: Sequence[Option],
    flat: Mapping[str, Any],
    settings_defaults: Mapping[str, Any],
) -> None:
    """Spell every value not yet given that the settings defaults would change."""
    for option in targeted:
        value = flat[option.target or ""]
        if (
            option.name in given
            or _alternative_given(option, given)
            or (option.target or "").endswith(".endpoint")
        ):
            continue
        setting = _settings_value(option, settings_defaults)
        if setting is not _UNSET and setting != value:
            _spell(given, option, value)


def _spell_providers(
    given: dict[str, Any], spec: RunSpec, settings_defaults: Mapping[str, Any]
) -> None:
    """Spell each provider the model name or the settings would not yield."""
    for phase in PHASES:
        model = spec.model(phase)
        if model.provider != infer_provider(model.model) or (
            settings_defaults
            and not _provider_holds(spec, given, settings_defaults, phase)
        ):
            given[f"{phase}_provider"] = model.provider


def _merge_phases(given: dict[str, Any], flat: Mapping[str, Any]) -> None:
    """Replace per-phase model values that agree with the unprefixed option."""
    for name in (*MODEL_FIELDS, "openrouter_provider"):
        per_phase = [f"{phase}_{name}" for phase in PHASES]
        if not any(key in given for key in per_phase):
            continue
        phase_values = [flat[OPTIONS[key].target or ""] for key in per_phase]
        if phase_values[0] == phase_values[1]:
            for key in per_phase:
                given.pop(key, None)
            given[name] = phase_values[0]
