# AutoExcerpter Test Suite

## Layout

```text
tests/
├── conftest.py            # installs the harness; shared fixtures and builders
├── recording_events.py    # run events recorded for assertions
├── matrix_golden.py       # golden JSON of the request and image matrices
├── batch/                 # request bodies, jobs, plan, clients, finalize and wait
├── cli/                   # help snapshots, exit codes, warnings, interrupt,
│                          # heartbeat and the README option tables
├── common/                # autoexcerpter/common/ and the harness
├── core/                  # plan and run, spec, settings, state, extension seam
│                          # and the package structure
├── imaging/               # page sources, rendering, image settings and presets
├── llm/                   # clients, options, capabilities, schemas, attempts
├── output/                # item paths, the store, resume, render, drop and
│                          # page candidates
├── pipeline/              # item processing, pages, discovery, context, cleaning
├── rendering/             # transcription, Markdown, DOCX, equations, page
│                          # numbers, citations and OpenAlex
├── ui/                    # the wizard, run screen and parity with the CLI
└── characterization/      # end-to-end runs compared with golden files
    ├── adapter.py         # run_tool() and run_batch_command()
    ├── fakes*.py          # fake chat model, OpenAlex and batch services
    ├── inputs.py          # generated PDFs and image folders
    ├── golden.py          # snapshot normalization and golden comparison
    ├── test_*.py          # one file per flow (see below)
    ├── fixtures/openalex/ # recorded OpenAlex answers
    └── golden/<case>/
```

Test files follow `test_<module>.py` naming; find the tests for a module by its
name.

## Hermetic Harness

`tests/common/harness.py`, installed by `tests/conftest.py`, isolates every test from the
machine it runs on. At session start it removes every environment variable that may hold
a provider key and points the home and `XDG_*` variables at a session temp directory. Each
test then gets its own folder under `tmp_path` for the home and temp variables, the
default settings file (`config/settings.yaml`) and the default logs directory of a tool
that has one, so a real settings file in the repository is never read.

A test fails when it

- connects to a non-loopback address;
- starts the tool or a clipboard program as a subprocess (the helper processes that
  render page images are allowed, and switched off unless a test asks for them);
- writes outside the pytest base temp directory. The `write_guard` fixture lets a test
  consume an expected write, as the golden update does.

The harness also removes the log handlers a test installed. Outside `tests/common/`, the
autouse `_fast_commits` fixture lets SQLite commit without flushing to the disk and keeps
the rollback journal in memory; transactions and locks work as in a real run.

## Shared Tests

`tests/common/` tests the modules of `common/` and holds the harness. AutoExcerpter,
ChronoMiner and ChronoTranscriber carry the same files, which differ only in the package
name. `tests/common/MANIFEST.json` pins each file by the SHA-256 of its text with the
package name replaced by `{package}`, and `tests/common/test_manifest.py` checks this
manifest and the one of `common/`. A test that needs a tool's own options, prompts or
store tables belongs in the tool's other test folders.

## Running Tests

Run from the repository root. Pass `--basetemp` when two runs share the worktree,
so their temp directories do not collide.

```powershell
# Full suite
uv run pytest

# One directory, file or test
uv run pytest tests/pipeline/
uv run pytest tests/output/test_render.py
uv run pytest tests/characterization/test_batch.py -q `
    -p no:cacheprovider --basetemp "$env:TEMP\ae-batch"

# Coverage, with the data file kept outside the repository
$env:COVERAGE_FILE = "$env:TEMP\autoexcerpter.coverage"
uv run pytest -p no:cacheprovider --basetemp "$env:TEMP\ae-cov" `
    --cov=autoexcerpter --cov-report=term
```

Test dependencies are part of the dev extra: `uv sync --all-extras`. No test
calls a real provider.

## Golden Files

Golden files hold the help texts (`cli/golden/help/`), the request and image
matrices (`llm/golden/`, `imaging/golden/`), the read-backs of the transcription,
Markdown and DOCX writers (`rendering/golden/readback/`), a recorded wizard
session (`ui/golden/`) and the characterization runs. To accept a deliberate
change, rerun the affected test file with `AE_UPDATE_GOLDEN=1` (PowerShell:
`$env:AE_UPDATE_GOLDEN = "1"`), which rewrites its golden files, and review the
diff.

## Characterization Tests

The tests in `tests/characterization/` run the real CLI code paths in process.

- `run_tool()` and `run_batch_command()` in `adapter.py` build the command line
  with a temporary settings file and dummy provider keys and call
  `autoexcerpter.__main__.main`. The returned `RunResult` holds the exit code,
  the JSON summary line, the console output, the files the run created and the
  requests the fake chat model received.
- The autouse fixtures `fake_llm` and `fake_openalex` replace the provider
  classes and OpenAlex requests, so the real provider, retry and parsing code
  runs without a network. The `fake_batch` fixture replaces the batch SDK clients.
- A golden case holds every created file (with text dumps of the `.docx` and of
  `autoexcerpter.sqlite`, and paths, dates, durations, hashes and versions
  replaced by placeholders), `summary.json` (exit code and JSON line) and
  `requests.json` (client constructions, request digests and OpenAlex requests).

| File | Flow |
| --- | --- |
| `test_batch.py` | `--batch`, `batch check` and `batch cancel` |
| `test_batch_wait.py` | `batch check --wait` |
| `test_client_factory.py` | the real client factory per provider |
| `test_heartbeat_file.py` | the progress file of a run and a wait |
| `test_inputs_outputs.py` | every input type and output option |
| `test_open_items.py` | several items open at once (`--open-items`) |
| `test_pdf_openai.py` | PDF input with enforced structured output |
| `test_response_formats.py` | every response format per provider |
| `test_response_formats_all_providers.py` | json and text on every provider |
| `test_resume_flows.py` | resume and run control |
| `test_run_stop.py` | a run that a provider stops (exit code 3) |
| `test_scanned_pdf.py` | a scanned PDF under native resolution |
| `test_schema_folders.py` | schema replacement, refusal and recorded hashes |
| `test_store_output.py` | the database across reruns and items |
| `test_summary_verification.py` | checking a summary against its transcription |

## Fixtures

Shared fixtures live in `tests/conftest.py`: `write_guard`, the `make_spec` and
`make_settings` builders, `make_pdf`, `temp_dir`, `mock_api_keys`, the
image-settings helpers and the citation samples. The harness there also treats
`OPENALEX_*` variables as secrets. The characterization fixtures (`fake_llm`,
`fake_openalex`, `fake_batch`, `golden`, `docs_dir`) live in
`tests/characterization/conftest.py`, and `sleeps` in `tests/llm/conftest.py`.

## Writing New Tests

- Name files `test_<module>.py`, functions `test_*`.
- Write only under `tmp_path`.
- Mock external services; no test calls a real LLM endpoint.
- Run the tool in characterization tests only through `adapter.py`.
- Async tests need no marker: `asyncio_mode = "auto"` is set.
