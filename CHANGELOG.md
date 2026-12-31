# Changelog

- **v1.24.0** (31 December 2026) -- Update PyMuPDF to 2.3 and the OpenAI, Anthropic
  and Google SDKs to 3.77, 2.25 and 3.12 respectively. Declare the prompt-toolkit
  dependency used by the interactive prompts. The uv resolver now requires LangSmith
  0.18.3 or later for meteorjson.
- **v1.23.1** (30 December 2026) -- Summaries of documents without a usable
  transcribed bibliography list the consolidated citations again, as
  "Consolidated References". This applies when no copied list has a recognized
  heading or runs on to a second page, which also keeps a lone publisher's
  catalog or notes page from standing in for the references. Run `render` to
  update existing summaries.

- **v1.23.0** (29 December 2026) -- Use `--verify-summary` to have the summary
  model check each draft bullet against the page transcription in direct runs.
  The check is off by default. With or without verification, the standard
  prompt gives the page's main results and qualifications more room and aims
  for about a quarter of the original text. Resuming keeps finished summaries
  as written. A copy of the packaged schema in a custom folder follows the
  length limits in that file.

- **v1.22.1** (28 December 2026) -- PDF rendering helpers now start Python
  with `-P`. This keeps Python from adding the working folder to the front
  of the import path, where a file could shadow a standard library module.
- **v1.22.0** (28 December 2026) -- Redo selected pages without replacing the
  rest of a document. `run --redo summary --pages LIST` uses the stored
  transcription. `run --redo page --pages LIST` reads the input again before
  summarizing. The first redo adds a `page_candidates` table to the store.
  Use `candidates` to compare versions, accept or reject a candidate, or restore
  a previous version. Acceptance updates the selected pages, affected citations
  and rendered files. Set `images.check_orientation: true` to check for sideways
  PDF tables. Direct runs ask the transcription model which way to turn likely
  cases and count the question's tokens under `orientation`. Uncertain pages
  keep their original image and carry a review flag. Batch runs only flag
  suspected pages. The check is off by default.
- **v1.21.1** (26 December 2026) -- Require LangChain Core 1.9.6 or later
  so new installations pull in a LangSmith release that uses meteorjson.
  The lockfile pins LangSmith 0.18.3 and drops orjson. The uv resolver
  requires pyasn1 0.6.5 or later.
- **v1.21.0** (26 December 2026) -- Markdown and Word summaries copy the
  transcribed bibliography in scan order. The separate SQLite citation index
  and OpenAlex lookups remain on by default. `--no-citations` disables both
  for direct and batch runs.
- **v1.20.1** (24 December 2026) -- Reasoning effort `none` turns thinking off on the
  Claude models that think by default and allow it (Haiku 5.5, Opus 5, Sonnet 5, Sonnet
  5.5) and becomes `low` on those that always think (Opus 5.5 and 5.6, Sonnet 5.6,
  Fable, Mythos), which ran at their default effort until now. An answer that Anthropic
  reports as missing the enforced schema (`stop_reason` `schema_enforcement_failed`) no
  longer counts as a success: a synchronous call sends the request again within the
  attempts of `validation_failure`, else the unit fails with `error_type`
  `schema_failed`, as a batch item does. An answer that stopped because the model's
  context window was full (`stop_reason` `model_context_window_exceeded`) fails as
  `truncated` instead of being kept as complete.
- **v1.20.0** (24 December 2026) -- The model tables are brought up to 24 December 2026.
  Gemini Helium gets its own thinking levels and its output limit of 65,536 tokens
  instead of 8,192, which cut long pages short; Gemini Carbon is held to the 32,768
  tokens that every kind of call accepts; Claude Mythos 5, `chat-latest`, the OpenAI
  cyber, healthcare and legal models, Gemini 3.5 Flash-Lite, the Gemini `-latest`
  aliases and GLM-5.4 have entries of their own. Models that OpenAI, Anthropic or Google
  mark as deprecated, retired or shut down leave the tables, among them GPT-4o, GPT-4.1,
  GPT-5, GPT-5.1, the o-series, Claude Sonnet 4.5 and Opus 4.5 and Gemini 2.5 Flash and
  Pro: such a name now gets the conservative profile of an unknown model, without
  structured output or reasoning parameters. OpenRouter models take their abilities from
  a dated copy of OpenRouter's model list, one entry per model id, so that models such
  as Llama 4, Mistral 5 and Muse are accepted for images, and a documented effort level
  is sent as it is, `max` included, instead of as a token budget. Gemini models that
  document `xhigh` receive it, and Gemini 2.5 Flash-Lite now follows the reasoning
  effort. The model suggestions of the wizard name current models.
- **v1.19.1** (24 December 2026) -- Runs spend less time on their own work, most of all
  runs over many short documents and over scans. Writes that wait together share one
  commit, and page images that are wanted faster than one process renders them are built
  in up to four helper processes. MuPDF's cache of decoded scans is emptied regularly,
  which lowers the memory of long runs. All documents of a run share one client per
  phase, at most four pages are rendered at once, batch submissions render four pages
  ahead, and batch results are stored in blocks. Requests, page images and stored
  results are unchanged.
- **v1.19.0** (24 December 2026) -- A run whose transcription model is known not to
  accept images, such as `o3-mini`, or whose custom endpoint sets
  `supports_vision: false`, now stops at planning with exit code 2 instead of failing
  page by page. A model name the capability table does not know still runs, with a
  warning. The shared modules lose four functions no tool called.
- **v1.18.2** (24 December 2026) -- `autoexcerpter --help` and the help of every command
  start in about half the time, since the run command and the libraries behind it now
  load only when a run starts. Runs behave as before.
- **v1.18.1** (24 December 2026) -- The shared modules lose code no tool called, above
  all the one-step batch submission that the separate upload and create steps had
  replaced, and the four image preset functions become one table. The tests of the
  shared modules are now the same files in AutoExcerpter, ChronoMiner and
  ChronoTranscriber, pinned by a manifest beside them. Injected defects showed 210 of
  them to be redundant, and these are gone. Runs behave as before.
- **v1.18.0** (20 December 2026) -- The capability table adds OpenAI's
  gpt-6.3-astra with the reasoning efforts `low` to `max` and structured outputs but
  no Flex processing, and the wizard lists it among its model suggestions.
- **v1.17.1** (6 December 2026) -- The Google clients now state the setup they
  support, the Gemini Developer API with an API key sent through `httpx2`. Batch and
  chat clients pass `vertexai=False`, and both refuse `GOOGLE_GENAI_HTTP_CLIENT=httpx`
  and a true `GOOGLE_GENAI_USE_VERTEXAI` or `GOOGLE_GENAI_USE_ENTERPRISE` with an
  error naming the variable; before, these settings silently skipped the capture
  hooks or sent requests to Vertex AI. The characterization tests clear these
  variables, so the goldens no longer depend on the machine. The `common/` files
  match ChronoTranscriber v1.19.1.
- **v1.17.0** (6 December 2026) -- Moved to the next majors of the provider SDKs:
  `openai` 3.65, `anthropic` 2.17 and `google-genai` 3.7 with
  `langchain-google-genai` 4.5.4. The three SDKs now send through `httpx2`, so the
  shared clients, capture hooks, timeouts and retry classification use `httpx2`
  in place of `httpx`. Batch requests pin the Anthropic API version 2023-06-01,
  which still accepts `temperature`, `top_p` and `top_k` for older models, and the
  Gemini API version `v1beta`, which serves the preview models; both match what
  the LangChain chat classes send. Anthropic's schema transform now drops the
  `type` beside an `enum`. The `common/` files match ChronoTranscriber v1.19.0.
- **v1.16.0** (6 December 2026) -- The shared capability table resolves the
  generally available Gemini 4 models `gemini-4-carbon`, `gemini-4-neon` and
  `gemini-4-hydrogen` to rules of their own, modeled on `gemini-4-argon`: a context
  window of 1,048,576 tokens, 65,536 output tokens, structured output, image input
  and the thinking levels each model page lists (low to high for Carbon, low to
  xhigh for Neon and Hydrogen). Before, they fell through to the generic Gemini
  rule, which clamped output to 8,192 tokens and sent no thinking level.
- **v1.15.0** (6 December 2026) -- Refreshed dependencies within their current
  majors: `langchain-core` 1.9.1, `langchain-openai` 1.8.7, `langchain-anthropic`
  1.9.0, `httpx` 0.29.0, and the dev tools `ruff` 0.17.6, `pytest-asyncio` 1.5.0,
  `pytest-cov` 7.1 and `types-PyYAML` 6.0.12.20261122, with their floors raised to
  match. `google-genai` is capped below 3, and `langchain-google-genai` stays at
  4.4.3 because 4.5 requires `google-genai` 3. No dependencies were removed.
  Major releases of `anthropic` (2.17.0), `openai` (3.65.0) and `google-genai`
  (3.7.0) are held for a separate migration. With langchain-core 1.9 a raw
  message that arrives without an id gets a generated `lc_` id, so the raw
  response stored for it carries that id where it held `null`. No source change.
- **v1.14.0** (29 November 2026) -- PyMuPDF moves from 1.28.2 to 2.2, and the
  requirement becomes `PyMuPDF>=2.2,<3`. PyMuPDF 2.0 fixes CVE-2026-82035, a path
  traversal in the font extraction of its command line, for which the 1.x line has
  no fixed release; AutoExcerpter never calls that path. PyMuPDF 2.x requires
  new packages, so the lockfile adds pymupdf-layout, pymupdf4llm, onnxruntime,
  numpy, networkx, psutil and tabulate with their dependencies. Its MuPDF rounds
  pixmap edges outward, so a PDF page whose rendered width falls just above a
  whole pixel comes out one pixel wider; the model size caps still hold. No source
  change.
- **v1.13.1** (25 November 2026) -- The capability table no longer lists Flex
  processing for gpt-6.2-sol and gpt-6.2-astra. OpenAI publishes no Flex price
  for them and its API refuses `service_tier=flex`, so a run with the `flex`
  tier failed on every request. These models now get no tier, with the usual
  warning.
- **v1.13.0** (17 November 2026) -- The capability table knows gpt-6.2-sol and
  gpt-6.2-astra. Both take text and image input with structured outputs and
  the reasoning efforts `low` to `max`, so `none` and `minimal` become `low`.
  gpt-6.2-sol otherwise takes the settings of gpt-6.1-sol and gpt-6.2-astra
  those of gpt-6-astra (Flex processing, image detail, prompt caching), and the
  wizard suggests both models.
- **v1.12.0** (14 November 2026) -- The two packaged schemas can be replaced.
  The repeatable flag `--schemas-dir` and the settings list `schemas_dirs` name
  user folders in which a `transcription_schema.json` or `summary_schema.json`
  replaces the packaged file of that name; the same file name in two user
  folders is an error naming both files. A replacement is checked at the start
  against the fields the code reads and is refused, with the file and the field
  named, when one of them is missing or of another type. Every run records the
  hashes of the schemas it sends in its run record
  (`transcription_schema_sha256` and `summary_schema_sha256` in `runs.spec`). A
  run that would write pages or summaries into a document while leaving in
  place a done one made under another recorded schema is refused, also for
  batch results finalized earlier and for the summaries a `batch check`
  submits. `--force` is never refused, and neither are units of unknown
  schema. No table of the store changes.
- **v1.11.1** (14 November 2026) -- The docstring of the batch wait line now
  states only its fixed prefix, `Waiting for batches`, and no longer describes
  how other programs read the log. The line itself and the tool's behavior are
  unchanged.
- **v1.11.0** (14 November 2026) -- The repository ships a skill for coding
  agents in `skills/autoexcerpter/`. `SKILL.md` gives the steps of a job (dry run,
  sample, run, verify), the conventions for outputs, page ranges and context files,
  and the handling of resumed and failed items; `batch.md` covers the two phases of
  a batch job. The skill defers to the README and `--help` for flags and behavior,
  and the README's new Agent Skill section says how to install it. The tool's code
  and behavior are unchanged.
- **v1.10.0** (13 November 2026) -- `run` gains `--open-items N` (default 1),
  which keeps several items open at once. `--concurrency` now bounds the requests
  of the whole run, and `--open-items` sets how many items share them: a further
  item opens whenever the open ones have fewer pages left than `--concurrency`,
  so a folder of short documents keeps every request slot busy. On 40 two-page
  documents against an endpoint answering after 1 s, a run at `--concurrency 16`
  took 87 s with one open item and 16 s with eight. Items store their citations
  and write their files one at a time, and the summary, the exit code and the
  failure list keep the item order whatever the timing. A provider stop opens no
  further item and closes every open item as an interrupted one; Ctrl+C cancels
  them all and leaves no lease held. An item that was only opening when the run
  stopped is left as it was, also under `--force`, and counts as not started.
  The option has no effect with `--batch` or on a single item, and the run warns
  when it is given there. The stored run spec records `run.open_items` only
  above 1. With the default of 1 a run behaves as before. The shared package
  gains `common/scheduler.py`, and the page sources of all PDFs share one lock
  for PyMuPDF.

- **v1.9.0** (13 November 2026) -- AutoExcerpter now reads input folders by the
  rules ChronoMiner and ChronoTranscriber follow. A folder input gives only its
  own PDFs and the image folders that are the folder itself or one of its direct
  subfolders. A run over a deeper tree needs the new `--recursive` flag; without
  it the run warns how many items it left in subfolders. Items are processed and
  numbered in the natural order of their paths below the input folder, PDFs and
  image folders together (`page_2` before `page_10`, letter case ignored).
  `--select N` can therefore name another item than before, and a `--select` name
  search now matches the whole relative path. `--files` takes item paths relative
  to the input folder, with forward or back slashes, at every level of the tree. A
  bare file or folder name still works when exactly one item has it; a name
  several items share is refused with its candidates, and `./name` then selects
  the item in the input folder itself. Two spellings of one path give one item,
  and a path that leaves the input folder is refused. Discovery no longer enters
  `.mabillon` folders or directory links, Windows junctions included. A
  `run --batch` renders and submits page images in slices of at most 64 MiB, so a
  long book becomes several batch submissions and is never held in memory whole.
  The shared package gains `common/discovery.py`. Document names and output paths
  are unchanged, so existing output folders resume as before.

- **v1.8.0** (13 November 2026) -- A run that a provider stops ends with the new
  exit code 3. When the attempt context of `ext.py` answers a failed call with
  the new decision `STOP`, the requests already sent finish and are stored, no
  further unit and no further item starts, the item in work keeps its stored pages
  and writes no file, and its lease is released; the final error line and the new
  `stopped` field of the `--json` line name the reason, `--help` lists the exit
  code, and a rerun resumes with the rest. Planning reads the database of an
  output folder once and classifies all its items from that read, which cut the
  planning of 1,000 stored documents from 13 s to 2.7 s. The stored message of a
  failed attempt names the transport error behind it, for example
  `(cause: httpx.ReadTimeout)`. The shared package gains `Decision.STOP`,
  `RunStopped`, `StopSignal`, `heed_stop`, `ExitCode.STOPPED` and the
  connection-level `resume_state`.
- **v1.7.2** (9 November 2026) -- The tests of the decision parser, the page
  types, the decision images and the stale-unit triggers carry type annotations, so
  `mypy autoexcerpter tests` passes again; no behavior changes.
- **v1.7.1** (8 November 2026) -- pyasn1 moves from 0.6.4 to 0.6.5 in
  `uv.lock` for GHSA-2qm8-x737-gmw5, GHSA-9m75-vc3g-4x39, GHSA-fm9c-5rcf-2q5p
  and GHSA-mm57-4v3p-rchx. No source change.
- **v1.7.0** (8 November 2026) -- Native PDF renders now stay within the
  `max_pixels_per_page` memory guard (24 MP) like numeric renders and record
  `memory_guard` when it lowers the zoom. A shared `check_request_size` in
  `common/provider_requests.py` holds every request to its provider's limits: each
  image, the context image included, within the family's per-image payload limit, and a
  Google request's images and prompt text together within 20 MB; a request over a limit
  is not sent and fails its page or chunk with the reason, while the rest of a batch is
  submitted and requests within the limits are unchanged.
- **v1.6.0** (8 November 2026) -- Gemini models at `--image-detail original` now get
  their pages at the rendered size, without the 768x1536 box and its padding, and every
  image part of synchronous and batch requests carries media resolution `ultra_high`;
  before, Google dropped `original` and sent the box-fitted page at `high`. The shared
  `common/image_presets.py` sets the Google section accordingly and adds
  `native_render_unbounded`, which the local check of native renders now calls;
  ChronoTranscriber, ChronoMiner and AutoExcerpter carry the same copy. The warning that
  a resize profile discards native resolution no longer appears for pages sent unscaled.
- **v1.5.0** (7 November 2026) -- Refreshed dependencies within their current majors:
  `langchain-core` 1.7.6, `langchain-openai` 1.7.4, `langchain-anthropic` 1.7.10,
  `langchain-google-genai` 4.4.3, and the dev tools `ruff` 0.17.4, `pytest-asyncio`
  1.4.1.post1, and `types-PyYAML` 6.0.12.20261103, with their floors raised to match.
  No dependencies were removed. Major releases of `anthropic` (2.6.0), `openai`
  (3.46.0), `google-genai` (3.0.0), and `PyMuPDF` (2.1) are held for a separate
  migration.
- **v1.4.0** (6 November 2026) -- `run` takes `--presence-penalty`,
  `--frequency-penalty`, `--top-k`, `--min-p` and `--repetition-penalty`, each also
  per phase (`--transcription-...`, `--summary-...`) with a fallback to the
  unprefixed flag, settable from `defaults:` like `--temperature`. Unset, a request
  is unchanged. A set value goes to the providers that take it: OpenRouter and
  custom endpoints get all five, Google models that take samplers the penalties and
  `top_k`, Anthropic `top_k` when no thinking is sent; the OpenAI Responses API
  takes none of them. Elsewhere the run warns that the value has no effect, and the
  dry-run view drops it. The shared `common/` modules `provider_requests.py`,
  `spec_view.py` and `standard_options.py` are synced with ChronoMiner and
  ChronoTranscriber.
- **v1.3.0** (6 November 2026) -- `run` takes `--openrouter-provider NAME`, and per
  phase `--transcription-openrouter-provider` and `--summary-openrouter-provider`,
  which fall back to it; the flag pins the provider that serves the phase's
  OpenRouter model requests: each request then carries OpenRouter's routing object
  `{"order": [NAME], "allow_fallbacks": false, "require_parameters": true}` as
  `provider`, so one provider serves the run and a request it cannot serve fails
  instead of going to another provider. The flag is set on the command line only;
  for other providers it has no effect and says so, and the dry-run spec shows it
  for OpenRouter models. Decision-model requests keep OpenRouter's routing. The
  shared `common/` modules `provider_requests.py`, `spec_view.py` and
  `standard_options.py` are synced with ChronoMiner and
  ChronoTranscriber.
- **v1.2.1** (5 November 2026) -- A rerun of `run` after a killed run no longer skips
  the killed run's items for the 10 minutes its leases stay valid. Before the run it
  reads the leases on its items again every 90 seconds; a lease whose expiry does not
  move belongs to a run that has stopped, and the rerun waits until it expires and
  then processes the item, while an item whose lease is renewed stays blocked and
  exits 1. A leased document without stored units is now blocked at planning.
- **v1.2.0** (1 November 2026) -- Refresh the dependencies within their current majors
  (among them `langchain-core`, `langchain-openai` and `langchain-anthropic` to 1.7,
  `langchain-google-genai` to 4.4, `openai` to 2.54, `anthropic` to 0.125,
  `google-genai` to 2.34 and PyMuPDF to 1.28.2) and cap `anthropic`, `openai` and
  PyMuPDF below their next majors. PDF code imports `pymupdf` instead of the deprecated
  `fitz`, whose warning broke the interrupt handshake. A new `error_type_of` in
  `common/capture.py` keeps stored error types at their provider names under the
  LangChain 1.7 error wrappers, so a server error is still recorded as
  `InternalServerError`. The shared capability table adds `gemini-4-argon` and corrects
  the context limit of `gemini-3.8-flash` and `gemini-3.7-flash` to 1,048,576 tokens.
- **v1.1.10** (30 October 2026) -- A complete item no longer takes a requested
  file the store holds no record of as current: such a file is rendered, so the
  overwrite guard records it when it matches the rendering and otherwise keeps
  it with a warning. The vendored common package matches ChronoTranscriber
  v1.2.3.
- **v1.1.9** (30 October 2026) -- The vendored common package matches
  ChronoTranscriber v1.2.2: a write that creates, writes, resets or deletes a
  document's units marks every rendered file of the document stale, and
  rendering clears the flag of each file it records. AutoExcerpter behaves as
  before, since a run already marked an item's files stale when it started to
  work the item.
- **v1.1.8** (30 October 2026) -- The vendored common package matches
  ChronoTranscriber v1.2.0: it gains the classifier file format
  (`classifiers.py`), the shared decision-model call loop
  (`decision_runner.py`), the classification store component
  (`classify_store.py`), a decision-image helper and the classifier options,
  and the decision parser now rejects scores outside their levels and keeps
  the usage of malformed answers. A store migration is refused while another
  run holds a live lease. AutoExcerpter registers no classification component
  and none of its commands uses the new modules, so its behavior is unchanged;
  the tests of the vendored modules come along, with `pytest-asyncio` as a
  development dependency.
- **v1.1.7** (29 October 2026) -- The Pillow requirement is raised to
  13.0, the first release that fixes the FlashPix, TIFF-writer and
  multi-frame loader advisories, so that no install resolves a vulnerable
  Pillow. The lock already held 13.0.0.
- **v1.1.6** (29 October 2026) -- The vendored common package matches
  ChronoTranscriber v1.1.1: it gains `decisions.py` (request bodies and typed
  answers for OpenAI's `/v1/decisions` and OpenRouter's decision API),
  `decision_client.py`, `page_types.py`, the shared decision-model options and
  the `decisions` settings schema. No command uses them yet, so behavior is
  unchanged.
- **v1.1.5** (27 October 2026) -- The capability table knows `gpt-6.1-terra`:
  it takes text and image input and structured outputs like `gpt-6.1-sol`,
  accepts the reasoning efforts none to max, and shares the GPT-6 handling of
  verbosity, Flex and prompt caching. Before, the model resolved as text-only
  and transcription refused it. The vendored `common/` modules now meet the
  Google docstring rules as well, so ruff no longer exempts them. Two timing
  tests, the OpenAlex polite-delay spacing and the page start gate, allow
  wider scheduling delays, since a start recorded late under a parallel test
  run shortens the next measured gap.
- **v1.1.4** (27 October 2026) -- Ruff now checks docstrings with its
  pydocstyle rules under the Google convention, outside the tests and the
  vendored `common/` package. Multi-line summaries become one-line summaries
  followed by a description, the protocol members and `Parser.error` gain
  docstrings, and docstrings that show LaTeX backslashes are raw strings.
  Behavior is unchanged.
- **v1.1.3** (26 October 2026) -- Security patch: the lockfile moves Pillow to
  13.0.0, which closes the Pillow 12.3.0 advisories, among them the TIFF decoder
  reads GHSA-c6hw-5grf-ff96 and GHSA-q45j-58j2-45rg and the MIC frame-count loop
  GHSA-22hg-r758-rrw9, which scanned page images can reach. Dependency versions
  only; no code changes.

- **v1.1.2** (24 October 2026) -- Security patch: the lockfile moves certifi to
  2026.10.23, which closes GHSA-6q48-6c7w-9gw2, and urllib3 to 2.8.0, which closes
  GHSA-8988-9cw3-xx77, GHSA-vxq7-64xx-v4gw and GHSA-gh4c-6fx4-qh6g. Dependency versions
  only; no code changes.

- **v1.1.1** (21 October 2026) -- The longest run of consecutive page numbers
  that anchors a section now holds numbers of one type only. A chapter opening
  read as roman i before arabic 2, 3 and onward no longer joins the arabic run
  and makes the anchor roman, which rendered the whole body of a book in roman
  numerals; roman front matter stays roman and arabic content stays arabic.

- **v1.1.0** (21 October 2026) -- Every page of the transcription file now opens with
  `<page_break pdf="N"/>` (`image="N"` for image folders), so a page is the
  block from its marker to the next; the model's `<page_number>` tags stay where
  the page prints them. The transcription prompt tags only the page's own folio,
  never a chapter, section, figure, table, note or signature number, nor a second
  pagination. The page numbering checks each two-page spread flag against the
  neighboring scans and reads an unsupported one as a single page, numbered from
  the model's second number when only that number continues the previous page. A
  short run of numbers inside another numbering of the block, such as section
  numbers between folios, no longer anchors a section and takes the surrounding
  numbering, while runs after a real skip or repeat keep their own anchors.
- **v1.0.0** (19 October 2026) -- First release. The package `autoexcerpter`
  keeps its core free of terminal input and output: `run.py` holds the entry
  points `discover`, `plan` and `run`, which the command line (`cli/`) and the
  guided UI (`ui/`) both call, and the core reports progress through the run
  events of `events.py`. `spec.py` declares every option once in the option
  table `OPTIONS`, from which the argparse parser and the wizard steps are
  built, and resolves the flags into a frozen `RunSpec`. `settings.py` reads
  `config/settings.yaml`, else the packaged example, as typed machine values
  plus an optional `defaults:` block keyed by option names; a flag overrides a
  settings default, which overrides the code default. Each output folder holds
  one SQLite store, `autoexcerpter.sqlite`, with the runs and their effective
  specs, one document per item, one transcription unit and one summary unit
  per page, every provider response as received, the citations and the
  rendered files with their hashes. Five views (`page_text`, `page_summaries`,
  `document_citations`, `document_status`, `page_attempts`) form the read
  contract. A run leases each document it works on and resumes it from its
  stored units; `render` writes the files again and `drop` deletes stored
  documents, both without model calls. The batch layer (`batch/`) submits
  pages and summaries to the batch APIs of OpenAI, Anthropic and Google, and
  `batch check` collects, adopts or abandons the submissions. The logic shared
  with ChronoTranscriber and ChronoMiner is vendored byte-identically in
  `common/` and pinned by `MANIFEST.json`: the run store and its SQLite writer
  (`store`, `sqlite`), the provider request builder (`provider_requests`,
  `request_options`), the capability table and its sourced vendor facts
  (`capability_table`, `capability_facts`, `capabilities`), image presets and
  payloads (`image_presets`, `images`, `native`), retry and rate limits
  (`retry`, `rate_limit`, `http_timeouts`), the settings schema and loader
  (`settings_schema`, `settings_loader`), the wizard (`wizard`, `prompts`,
  `options`, `standard_options`), structured calls and attempt capture
  (`structured`, `capture`, `responses`, `usage`), the batch backends (`batch`,
  `batch_openai`, `batch_anthropic`, `batch_google`, `batch_reconcile`,
  `polling`), and the agent contract and heartbeat. AutoExcerpter's own logic
  covers the transcription and summary phases (`llm/`, `pipeline/`), citation
  consolidation and OpenAlex enrichment (`rendering/citations/`), the
  correction of printed page numbers (`rendering/page_numbering.py`), and the
  Markdown and DOCX renderers with native Word equations (`rendering/`). The
  extension seam `ext.py` ships pass-through hooks that a local access layer
  can replace: `register_args`, `extra_argv`, `settings_blocks`,
  `wizard_steps`, `startup`, `batch_allowed`, `key_variables`,
  `describe_access`, `client_options` and the `attempt` context around every
  model and batch call.
