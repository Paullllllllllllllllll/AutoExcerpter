---
name: autoexcerpter
description: >-
  Use AutoExcerpter to excerpt a paper, book or scan with a page-by-page
  transcription and summary. Resume runs, check batches, repair pages, review
  candidates, render or drop documents, or inspect autoexcerpter.sqlite,
  _transcription.md and _summary.md.
---

# AutoExcerpter

Run the tool from a clone set up under "Installation" in `<clone>/README.md`.
Look up the named README sections there, wherever the skill is installed.
Use absolute paths because uv runs the command in the clone. Read the JSON
line on stdout and the warnings on stderr. Use `<command> --help` for flags.
Restore temporary settings changes after the run, even on failure.

```bash
uv --directory <clone> run autoexcerpter <command> [options] --json
```

For a batch submission, check or cancellation, read [batch.md](batch.md)
first. For a correction or an existing output, see "Review or repair" below.
Get consent before `drop` or `--force`. A forced run resets the whole document,
even outside `--pages`. Forced rendering can overwrite manual edits.

## Produce an excerpt

1. Choose direct or batch processing. Read "Providers and Response Formats"
   to check access for each active stage. Keep the configured models and image
   settings unless the user asks for a change. Write beside each input by
   default, using `--beside-input` if the settings specify another destination.
2. Run `run --input <path> --dry-run` with the intended options. Check for exit
   0 and reconcile `to_process` and `skipped` with the requested items. Explain
   any `blocked`, `unstored` or `refused` entries using "Resume". For folders and
   page ranges, read "Input". Check the output directory, transcription and
   summary models, reasoning efforts, `summary.verify` and their sources in
   `spec`. Read "Model" for overrides and "Schemas" for custom instructions.
   A dry run only warns about missing keys.
3. For a large job, sample one item or its first pages with `--pages N`.
   Inspect the result, estimate total use from `usage.total.total_tokens`
   and give the user the projection before proceeding. Resume in the same
   output location with the full selection.
4. Run long jobs in the background and collect their final JSON.
   Read "Exit Codes and JSON Summary". For direct runs check exit 0, zero failed and
   blocked items, and the files in `outputs`. Verify coverage of the requested
   pages, including any skipped documents. Report missing pages and files.
   Exit 3 means the provider stopped. Check `stopped` and earlier failures,
   then resume when service returns. For other errors read "Troubleshooting".

## Review or repair

- For an existing excerpt, read "Store" and query `autoexcerpter.sqlite`
  through its views read-only. Close the connection after each query. For
  missing references check "Citations and OpenAlex". Report citations
  left unenriched when the lookup budget runs out.
- For a questionable reading, check the original scan, including orientation
  and cropped spreads. For a disputed claim, compare the summary with the
  transcription. Read "Summary" before enabling a second pass on a direct run.
- To change a saved page, read "Redoing Pages". Use the original input and
  output folder with `run --redo page --pages 68-68` for page 68, or `--redo
  summary` to keep its transcription. Inspect both versions with `candidates`
  before accepting or rejecting. Account for every requested page, check
  `refused`, `kept` and `stale`, and verify the rendered files after acceptance.
- To regenerate files or delete documents, read "Render" or "Drop". Preview
  the selection with `--dry-run`, then check what was written, removed,
  retained or refused.
