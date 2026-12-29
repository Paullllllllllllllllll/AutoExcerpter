"""Tests for spec.py: option table, code defaults, round trip, phase flags."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from autoexcerpter.llm.capabilities import detect_capabilities
from autoexcerpter.providers import infer_provider
from autoexcerpter.spec import (
    CONTEXT_NONE,
    DEFAULT_FORMATS,
    DEFAULT_MODEL,
    IMAGE_DETAILS,
    IMAGE_FORMATS,
    MODEL_SUGGESTIONS,
    OPTIONS,
    PHASES,
    PROVIDERS,
    REASONING_EFFORTS,
    RESPONSE_FORMATS,
    SERVICE_TIERS,
    SUMMARY_FORMATS,
    TRANSCRIPTION_FORMATS,
    VERBOSITIES,
    CitationSpec,
    Dpi,
    ImageSpec,
    InputSpec,
    ModelSpec,
    OutputSpec,
    RunControl,
    RunSpec,
    SpecError,
    SummarySpec,
    check_formats,
    effective_spec,
    model_suggestions,
    parse,
    recommended_images,
    resolve_candidates,
    resolve_spec,
    spec_from_effective,
    to_argv,
    with_transcription_format,
)

_DPIS: list[Dpi | None] = [None, "native", 150, 300]


def _code_defaults(path: str) -> RunSpec:
    return resolve_spec({"input": Path(path)}).spec


def _model(rng: random.Random) -> ModelSpec:
    provider = rng.choice(PROVIDERS)
    return ModelSpec(
        provider=provider,
        model=rng.choice(
            ["gpt-5.6-luna", "gpt-5.6-terra", "claude-x", "gemini-y", "v/m", "m y"]
        ),
        endpoint=rng.choice(["local", "remote"]) if provider == "custom" else None,
        reasoning_effort=rng.choice(REASONING_EFFORTS),
        verbosity=rng.choice(VERBOSITIES),
        max_output_tokens=rng.choice([None, 1, 4096, 128_000]),
        temperature=rng.choice([0.0, 0.7, 1.0, 2.0]),
        top_p=rng.choice([None, 0.0, 0.5, 1.0]),
        service_tier=rng.choice(SERVICE_TIERS),
        response_format=rng.choice([None, *RESPONSE_FORMATS]),
        openrouter_provider=rng.choice([None, "deepinfra", "-p"]),
        presence_penalty=rng.choice([None, -1.5, 0.0, 2.0]),
        frequency_penalty=rng.choice([None, 0.5]),
        top_k=rng.choice([None, 1, 40]),
        min_p=rng.choice([None, 0.0, 0.05]),
        repetition_penalty=rng.choice([None, 1.1]),
    )


def _spec(rng: random.Random) -> RunSpec:
    select = rng.choice([None, "1,3", "2-4", "Mennell"])
    every = select is None and rng.random() < 0.5
    files: tuple[str, ...] = ()
    if select is None and not every and rng.random() < 0.5:
        files = rng.choice([("a.pdf",), ("a b", "c.pdf")])
    transcription = _model(rng)
    summary = transcription if rng.random() < 0.3 else _model(rng)
    return RunSpec(
        input=InputSpec(
            path=Path(rng.choice(["in.pdf", "scans", "a b/c.pdf"])),
            select=select,
            all=every,
            files=files,
        ),
        output=OutputSpec(
            directory=rng.choice([None, Path("out"), Path("x y")]),
            formats=with_transcription_format(
                [f for f in SUMMARY_FORMATS if rng.random() < 0.6],
                rng.choice(TRANSCRIPTION_FORMATS),
            ),
        ),
        summary=SummarySpec(
            enabled=rng.random() < 0.5,
            verify=rng.random() < 0.5,
            context=rng.choice([None, CONTEXT_NONE, "Food History, Wages", "ctx.txt"]),
            fallback_context=rng.choice([None, "Prices, Wages", "fallback.txt"]),
        ),
        citations=CitationSpec(openalex=rng.random() < 0.5, enabled=rng.random() < 0.5),
        transcription_model=transcription,
        summary_model=summary,
        images=ImageSpec(
            dpi=rng.choice(_DPIS),
            detail=rng.choice([None, *IMAGE_DETAILS]),
            format=rng.choice([None, *IMAGE_FORMATS]),
            jpeg_quality=rng.choice([None, 1, 85, 100]),
            grayscale=rng.choice([None, True, False]),
        ),
        run=RunControl(
            force=rng.random() < 0.5,
            retranscribe=rng.random() < 0.5,
            concurrency=rng.choice([1, 16, 80]),
            batch=rng.random() < 0.5,
            dry_run=rng.random() < 0.5,
            json=rng.random() < 0.5,
        ),
    )


_MODEL_DEFAULT_VALUES: dict[str, list[Any]] = {
    "provider": list(PROVIDERS),
    "model": [
        "gpt-5.6-luna",
        "gpt-5.6-terra",
        "claude-x",
        "anthropic:claude-x",
        "v/m",
        "my-model",
    ],
    "endpoint": ["local", "remote"],
    "reasoning_effort": list(REASONING_EFFORTS),
    "verbosity": list(VERBOSITIES),
    "max_output_tokens": [1000, 4096],
    "temperature": [0.3, 1.0],
    "top_p": [0.5, 1.0],
    "service_tier": list(SERVICE_TIERS),
    "response_format": list(RESPONSE_FORMATS),
}

_DEFAULT_VALUES: dict[str, list[Any]] = {
    "select": ["1", "2-3", "Laudan"],
    "all": [True, False],
    "output": ["out", "x y"],
    "formats": [
        ["summary-md"],
        ["summary-docx"],
        ["transcription-txt", "summary-md"],
        list(DEFAULT_FORMATS),
    ],
    "summarize": [True, False],
    "verify_summary": [True, False],
    "context": ["auto", "none", "Default topics", "ctx.txt"],
    "fallback_context": ["none", "Fallback topics", "fallback.txt"],
    "citations": [True, False],
    "openalex": [True, False],
    "dpi": ["native", 200, 300],
    "image_detail": list(IMAGE_DETAILS),
    "image_format": list(IMAGE_FORMATS),
    "jpeg_quality": [80, 95],
    "grayscale": [True, False],
    "concurrency": [4, 16],
    "batch": [True, False],
    **_MODEL_DEFAULT_VALUES,
    **{
        f"{phase}_{name}": values
        for phase in PHASES
        for name, values in _MODEL_DEFAULT_VALUES.items()
    },
}

_IMAGE_FIELDS = {
    "dpi": "dpi",
    "image_detail": "detail",
    "image_format": "format",
    "jpeg_quality": "jpeg_quality",
    "grayscale": "grayscale",
}
_MODEL_FIELDS_WITHOUT_UNSET = {"max_output_tokens", "top_p", "response_format"}


def _expressible(spec: RunSpec, key: str, value: Any) -> bool:
    """Whether a settings default *key* leaves *spec* expressible as flags.

    Conservative: a default that touches an unset value without a spelling
    is dropped even where a more specific default would shadow it.
    """
    if key in _IMAGE_FIELDS:
        return getattr(spec.images, _IMAGE_FIELDS[key]) is not None
    chosen = spec.input.select is not None or bool(spec.input.files)
    if key == "select":
        return chosen or spec.input.all
    if key == "all":
        return not value or spec.input.all or chosen
    phase, _, name = key.partition("_")
    phases = [phase] if phase in PHASES else list(PHASES)
    name = name if phase in PHASES else key
    if name in _MODEL_FIELDS_WITHOUT_UNSET:
        return all(getattr(spec.model(p), name) is not None for p in phases)
    return True


def _defaults(rng: random.Random, spec: RunSpec) -> dict[str, Any]:
    """Return a random checked settings defaults block that *spec* can undo."""
    keys = rng.sample(sorted(_DEFAULT_VALUES), rng.randint(0, 10))
    if "select" in keys and "all" in keys:
        keys.remove("all")
    raw = {key: rng.choice(_DEFAULT_VALUES[key]) for key in keys}
    kept = {key: value for key, value in raw.items() if _expressible(spec, key, value)}
    return OPTIONS.check_defaults(kept)


def _resolved(argv: list[str], defaults: dict[str, Any]) -> RunSpec:
    return resolve_spec(OPTIONS.parse(argv), defaults).spec


def test_a_spec_survives_the_command_line_and_the_store() -> None:
    for seed in range(100):
        spec = _spec(random.Random(seed))
        assert parse(to_argv(spec)) == spec, seed
        stored = json.loads(json.dumps(effective_spec(spec)))
        assert spec_from_effective(stored) == spec, seed


def test_spec_from_effective_takes_defaults_for_fields_a_store_lacks() -> None:
    spec = _code_defaults("in.pdf")
    stored = {
        path: entry
        for path, entry in effective_spec(spec).items()
        if path not in {"run.batch", "citations.enabled", "summary.verify"}
    }
    assert spec_from_effective(stored) == spec


def test_spec_from_effective_refuses_an_incomplete_spec() -> None:
    stored = effective_spec(_code_defaults("in.pdf"))
    del stored["input.path"]
    with pytest.raises(SpecError, match="incomplete"):
        spec_from_effective(stored)


def test_to_argv_reproduces_the_spec_with_and_without_settings_defaults() -> None:
    for seed in range(200):
        rng = random.Random(seed)
        spec = _spec(rng)
        defaults = _defaults(rng, spec)

        argv = to_argv(spec, defaults)

        assert _resolved(argv, defaults) == spec, seed
        assert _resolved(argv, {}) == spec, seed


def test_to_argv_spells_out_values_the_settings_defaults_change() -> None:
    spec = _code_defaults("in.pdf")

    def argv(**defaults: Any) -> list[str]:
        return to_argv(spec, OPTIONS.check_defaults(defaults))[2:]

    assert argv(output="out") == ["--beside-input"]
    assert argv(context="Topics") == ["--context", "auto"]
    assert argv(fallback_context="Topics") == ["--fallback-context", "none"]
    assert argv(model="gpt-5.6-terra") == ["--model", DEFAULT_MODEL]
    assert argv(endpoint="local") == ["--provider", "openai"]
    assert argv(provider="openai", concurrency=16, context="auto") == []
    assert argv(summarize=False) == ["--summarize"]


@pytest.mark.parametrize(
    ("defaults", "option"),
    [
        ({"top_p": 0.5}, "top_p"),
        ({"summary_max_output_tokens": 100}, "summary_max_output_tokens"),
        ({"response_format": "json"}, "response_format"),
        ({"dpi": 300}, "dpi"),
        ({"grayscale": False}, "grayscale"),
        ({"select": "1"}, "select"),
        ({"all": True}, "all"),
    ],
)
def test_to_argv_rejects_a_default_without_an_unset_spelling(
    defaults: dict[str, Any], option: str
) -> None:
    with pytest.raises(SpecError, match=option):
        to_argv(_code_defaults("in.pdf"), OPTIONS.check_defaults(defaults))


def test_every_suggestion_reads_images_and_implies_its_provider() -> None:
    for provider, names in MODEL_SUGGESTIONS.items():
        for name in names:
            assert detect_capabilities(name).supports_vision, name
            assert infer_provider(name) == provider, name


def test_model_suggestions_per_provider() -> None:
    assert set(MODEL_SUGGESTIONS) == {"openai", "anthropic", "google", "openrouter"}
    assert model_suggestions("openai")[0] == DEFAULT_MODEL
    assert model_suggestions("custom") == ()
    assert model_suggestions()[0] == DEFAULT_MODEL
    assert set(model_suggestions()) == {
        name for names in MODEL_SUGGESTIONS.values() for name in names
    }


def test_model_options_suggest_names_without_enforcing_them() -> None:
    for name in ("model", "transcription_model", "summary_model"):
        option = OPTIONS[name]
        assert option.choice_provider is not None
        assert tuple(option.choice_provider()) == model_suggestions()
        assert option.choices is None
    assert parse(["--input", "x", "--model", "my-model"]).summary_model.model == (
        "my-model"
    )


def test_code_defaults_need_no_arguments_beyond_the_input() -> None:
    assert to_argv(_code_defaults("in.pdf")) == ["--input", "in.pdf"]


def test_to_argv_collapses_equal_phase_values() -> None:
    spec = _code_defaults("in.pdf")
    both_low = replace(
        spec, transcription_model=replace(spec.transcription_model, verbosity="low")
    )
    assert to_argv(both_low) == ["--input", "in.pdf", "--verbosity", "low"]
    split = replace(spec, summary_model=replace(spec.summary_model, model="m2"))
    assert to_argv(split) == ["--input", "in.pdf", "--summary-model", "m2"]


def test_custom_provider_without_endpoint_is_an_error() -> None:
    with pytest.raises(SpecError, match="endpoint"):
        resolve_spec({"input": Path("x"), "summary_provider": "custom"})


def test_missing_input_is_an_error() -> None:
    with pytest.raises(SpecError, match="input"):
        resolve_spec({})


def test_sources_cover_every_field() -> None:
    resolution = resolve_spec(
        {"input": Path("x"), "concurrency": 4}, {"summary_verbosity": "high"}
    )
    payload = effective_spec(resolution.spec, resolution.sources)
    assert payload["run.concurrency"] == {"value": 4, "source": "flag"}
    assert payload["summary_model.verbosity"] == {"value": "high", "source": "settings"}
    assert payload["output.formats"]["value"] == list(DEFAULT_FORMATS)
    assert payload["input.path"] == {"value": "x", "source": "flag"}
    assert len(payload) == len([o for o in OPTIONS if o.target is not None])


@pytest.mark.parametrize(
    "argv",
    [
        ["--input", "x", "--formats", "summary-txt"],
        ["--input", "x", "--temperature", "2.5"],
        ["--input", "x", "--top-p", "nan"],
        ["--input", "x", "--jpeg-quality", "0"],
        ["--input", "x", "--dpi", "-3"],
        ["--input", "x", "--all", "--select", "1"],
        ["--input", "x", "--output", "o", "--beside-input"],
        ["--input", "x", "--response-format", "xml"],
    ],
)
def test_invalid_arguments_exit_with_status_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as info:
        parse(argv)
    assert info.value.code == 2


def test_service_tier_applies_only_to_openai() -> None:
    values = {"transcription_provider": "anthropic", "transcription_service_tier": "x"}
    assert OPTIONS.inapplicable(values) == ["transcription_service_tier"]


def test_a_phase_openrouter_provider_wins_over_the_unprefixed_flag() -> None:
    argv = ["--input", "x", "--openrouter-provider", "deepinfra"]
    spec = parse([*argv, "--summary-openrouter-provider", "novita"])

    assert spec.transcription_model.openrouter_provider == "deepinfra"
    assert spec.summary_model.openrouter_provider == "novita"
    words = to_argv(parse(argv))
    assert words[words.index("--openrouter-provider") + 1] == "deepinfra"
    assert "--summary-openrouter-provider" not in words


def test_a_phase_sampler_wins_over_the_unprefixed_flag() -> None:
    argv = ["--input", "x", "--presence-penalty", "1.5", "--top-k", "20"]
    spec = parse([*argv, "--summary-presence-penalty", "0.5"])

    assert spec.transcription_model.presence_penalty == 1.5
    assert spec.summary_model.presence_penalty == 0.5
    assert spec.transcription_model.top_k == spec.summary_model.top_k == 20
    assert spec.summary_model.min_p is None
    words = to_argv(spec)
    assert words[words.index("--top-k") + 1] == "20"
    assert words[words.index("--summary-presence-penalty") + 1] == "0.5"
    assert "--summary-top-k" not in words


def test_recommended_images_fill_unset_fields() -> None:
    spec = ImageSpec(jpeg_quality=70)
    assert spec.over(recommended_images("openai")) == ImageSpec(
        "native", "original", "jpeg", 70, False
    )
    assert recommended_images("google").dpi == 300
    assert recommended_images("unknown") == recommended_images("custom")


@pytest.mark.parametrize(
    ("override", "stored", "expected"),
    [
        (
            None,
            ("transcription-txt", "summary-md"),
            ("transcription-txt", "summary-md"),
        ),
        (
            ("summary-docx",),
            ("transcription-txt",),
            ("transcription-txt", "summary-docx"),
        ),
        (
            ("transcription-md", "summary-md"),
            ("transcription-txt", "summary-docx"),
            ("transcription-md", "summary-md"),
        ),
    ],
)
def test_check_formats_replace_the_stored_ones(
    override: tuple[str, ...] | None,
    stored: tuple[str, ...],
    expected: tuple[str, ...],
) -> None:
    assert check_formats(override, stored) == expected


def test_files_select_items_by_exact_name() -> None:
    spec = parse(["--input", "scans", "--files", "a.pdf,b"])
    assert spec.input.files == ("a.pdf", "b")
    assert not spec.input.all
    with pytest.raises(SystemExit):
        parse(["--input", "scans", "--files", "a.pdf", "--all"])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--redo", "page"], "--redo needs --pages"),
        (["--redo", "page", "--pages", "68"], "write 68-68 for page 68"),
        (["--redo", "page", "--pages", "1,2", "--force"], "excludes --force"),
        (["--redo", "page", "--pages", "1,2", "--batch"], "excludes --batch"),
        (
            ["--redo", "summary", "--pages", "1,2", "--no-summarize"],
            "excludes --no-summarize",
        ),
    ],
)
def test_redo_needs_exact_pages_and_excludes_other_modes(
    argv: list[str], message: str
) -> None:
    with pytest.raises(SpecError, match=message):
        parse(["--input", "x.pdf", *argv])


def test_redo_survives_the_round_trip() -> None:
    spec = parse(["--input", "x.pdf", "--redo", "summary", "--pages", "68-68"])
    assert spec.run.redo == "summary"
    assert parse(to_argv(spec)) == spec


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ({"all": True}, "an input path is required"),
        ({"input": Path("x")}, "exactly one of --select, --files and --all"),
        ({"input": Path("x"), "all": True, "accept": True}, "--accept needs --pages"),
        (
            {"input": Path("x"), "all": True, "pages": "3", "reject": True},
            "write 3-3 for page 3",
        ),
        (
            {
                "input": Path("x"),
                "all": True,
                "pages": "3,4",
                "accept": True,
                "restore": True,
            },
            "at most one of --accept, --reject and --restore",
        ),
    ],
)
def test_candidates_takes_one_selection_and_one_action(
    flags: dict[str, Any], message: str
) -> None:
    with pytest.raises(SpecError, match=message):
        resolve_candidates(flags)
