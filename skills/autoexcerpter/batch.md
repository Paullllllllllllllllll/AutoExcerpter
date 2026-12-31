# AutoExcerpter batches

Use the command prefix and absolute paths in [SKILL.md](SKILL.md). For provider
support, submission recovery or cancellation, read "Batch Processing" in
`<clone>/README.md`. To check an existing job, start at collection.

## Submit

1. Plan and sample the job as in "Produce an excerpt" in the skill. Confirm
   that each active stage supports batches. Batch summaries take one pass.
   When settings enable `verify_summary`, use `--no-verify-summary` for the
   batch. If the user requires checked summaries, run directly instead.
2. Submit the selected items with `run --input <in> --batch --json` and the
   options from the dry run. Check `items_submitted` against the plan and
   report failures or skipped items. Exit 0 can mean work is still pending.

## Collect

1. Run `batch check --input <out> --wait --json` on the output folder from
   the plan. For files written beside an input, use its parent folder.
   Supply the same custom schema folders as at submission. The stored spec
   determines the models. The check collects transcriptions, submits any
   required summaries and collects them before writing the files.
2. Check for exit 0 and zero `pending`, `failed`, `unresolved` and `needs_run`.
   Verify the requested pages and each path in `outputs`. A selection made
   with `--pages` can leave the document partial by design.

## Recover or cancel

- On `stopped: timeout`, check later. For `needs_run`, review the commands
  in `rerun` and resume the affected documents. Rerunning the original
  `run` retries failed pages.
- For an unresolved submission, check the candidate batches before using
  `--adopt BATCH_ID`. If results cannot be downloaded, retry collection.
  Get consent before `--abandon SUBMISSION_ID`. The provider may still run
  that batch and a new submission can incur another charge.
- For an approved cancellation, select the intended batch IDs or output
  folder with `batch cancel`. Check its JSON for failed cancellations and
  collect already finished submissions.
