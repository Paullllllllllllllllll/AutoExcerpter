"""The run subcommand: plan and run, report on stderr, summarize on stdout.

Exit codes: 0 when every item completed or, under ``--batch``, was
submitted, 1 when an item failed or another run leases one, 2 for usage and
configuration errors (an input without items and a selection that matches
nothing included), 3 when a provider stopped the run, 130 on Ctrl+C or
Ctrl+Break. With ``--json`` exactly one JSON summary line goes to stdout on
every exit.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from autoexcerpter import ext
from autoexcerpter import run as core
from autoexcerpter.cli.heartbeat import with_heartbeat
from autoexcerpter.cli.parser import UsageError
from autoexcerpter.cli.reporter import StderrReporter
from autoexcerpter.common.contract import (
    USAGE_KEY,
    ExitCode,
    SummaryEmitter,
    usage_field,
)
from autoexcerpter.common.log_setup import configure_logging
from autoexcerpter.common.options import Condition, Option
from autoexcerpter.common.stale_leases import HeldLease, wait_for_stale_leases
from autoexcerpter.common.usage import Usage, UsageTotals
from autoexcerpter.llm import collect_usage
from autoexcerpter.settings import SettingsError, SpecError, load, resolve
from autoexcerpter.spec import OPTIONS, RunSpec, effective_spec

__all__ = [
    "condition_warnings",
    "dry_run_fields",
    "execute",
    "open_items_warning",
    "plan_fields",
    "report_usage_error",
    "summary_fields",
]

logger = logging.getLogger(__name__)


def summary_fields(  # noqa: PLR0913 - one keyword per summary field
    *,
    total: int = 0,
    complete: int = 0,
    failed: int = 0,
    skipped: int = 0,
    blocked: int = 0,
    submitted: int = 0,
    outputs: Sequence[str] = (),
    usage: Mapping[str, Usage] | None = None,
    stopped: str | None = None,
) -> dict[str, Any]:
    """Return the fields of the JSON run summary.

    *blocked* counts the items another run leases or a batch holds; they
    are among the *skipped* items too, and a leased one exits 1.
    *submitted* counts the items whose units went to batches under
    ``--batch``; *usage* holds the run's tokens per role; the summary adds
    their total. *stopped* is the reason a provider stopped the run, None
    when it did not.
    """
    return {
        "items_total": total,
        "items_complete": complete,
        "items_failed": failed,
        "items_skipped": skipped,
        "items_blocked": blocked,
        "items_submitted": submitted,
        "stopped": stopped,
        "outputs": list(outputs),
        USAGE_KEY: usage_field(usage),
    }


def plan_fields(run_plan: core.RunPlan) -> dict[str, Any]:
    """Return the fields a dry run adds to the counts of the run summary.

    ``to_process`` holds the items to process with their resume state and
    reused pages; ``skipped`` names the items left alone (complete, unstored
    and blocked); ``unstored``, ``blocked`` and ``refused`` list those items
    with the reason. ``spec`` holds the effective value and source of every
    run option. An item of a ``--redo`` run also lists its ``redo_pages``.
    """
    return {
        "to_process": [
            {
                "name": item.name,
                "state": item.state,
                "completed_pages": item.completed_pages,
                **(
                    {}
                    if item.redo is None
                    else {"redo_pages": [idx + 1 for idx in item.redo.pages]}
                ),
            }
            for item in run_plan.to_process
        ],
        "skipped": [item.name for item in run_plan.not_processed],
        "unstored": _reasons(run_plan.unstored),
        "blocked": _reasons(run_plan.blocked),
        "refused": _reasons(run_plan.refused),
        "spec": run_plan.resolved_spec(),
    }


def dry_run_fields(run_plan: core.RunPlan) -> dict[str, Any]:
    """Return the JSON summary of a dry run: the counts and the plan."""
    counts = summary_fields(
        total=len(run_plan.to_process),
        skipped=len(run_plan.not_processed),
        blocked=len(run_plan.blocked),
    )
    return {**counts, **plan_fields(run_plan)}


def _reasons(items: Sequence[core.PlannedItem]) -> list[dict[str, str]]:
    return [{"name": item.name, "reason": item.reason} for item in items]


def condition_warnings(
    flags: Mapping[str, Any], defaults: Mapping[str, Any], spec: RunSpec
) -> list[str]:
    """Return one warning per given option whose condition does not hold.

    Each conditional option of a phase is checked against that phase's
    resolved values; the warning names the flag or settings default that
    supplied the value. Values from code defaults never warn.
    """
    flat = effective_spec(spec)
    values = {
        option.name: flat[option.target]["value"]
        for option in OPTIONS
        if option.target is not None
    }
    offenders: dict[tuple[str, str], tuple[Condition, list[str]]] = {}
    for option in OPTIONS:
        condition = option.condition
        if condition is None or option.target is None or condition.holds(values):
            continue
        origin = _origin(option, (("flag", flags), ("settings", defaults)))
        if origin is None:
            continue
        rule = OPTIONS[origin[1]].condition or condition
        subject = condition.option.replace("_", " ")
        reason = f"the {subject} is {values[condition.option]}"
        offenders.setdefault(origin, (rule, []))[1].append(reason)
    messages = []
    for (level, name), (rule, reasons) in offenders.items():
        flag = OPTIONS[name].flag
        label = flag if level == "flag" else f"the settings default {name} ({flag})"
        messages.append(
            f"{label} applies {rule.describe()} and has no effect here: "
            + ", ".join(reasons)
        )
    return messages


def open_items_warning(
    flags: Mapping[str, Any], defaults: Mapping[str, Any], run_plan: core.RunPlan
) -> str | None:
    """Return the warning for an ``--open-items`` above 1 that has no effect.

    It has none under ``--batch`` and with fewer than two items to process;
    as in :func:`condition_warnings`, a code default never warns.
    """
    option = OPTIONS["open_items"]
    if run_plan.spec.run.open_items == 1 or run_plan.open_items > 1:
        return None
    origin = _origin(option, (("flag", flags), ("settings", defaults)))
    if origin is None:
        return None
    if run_plan.batch:
        reason = "the run submits to batch APIs"
    else:
        count = len(run_plan.to_process)
        reason = f"the run has {'no' if count == 0 else 'a single'} item to process"
    label = option.flag
    if origin[0] == "settings":
        label = f"the settings default {option.name} ({option.flag})"
    return (
        f"{label} applies only to several items without --batch and has no "
        f"effect here: {reason}"
    )


def _origin(
    option: Option, levels: Sequence[tuple[str, Mapping[str, Any]]]
) -> tuple[str, str] | None:
    """Return the level and option name that supply *option*, if not a default."""
    chain = [option.name]
    while (fallback := OPTIONS[chain[-1]].fallback) is not None:
        if fallback in chain:
            break
        chain.append(fallback)
    for level, given in levels:
        for name in chain:
            if name in given:
                return level, name
    return None


def report_usage_error(error: UsageError, argv: Sequence[str]) -> int:
    """Write a parse error like argparse does, plus the JSON line if asked."""
    sys.stderr.write(error.usage)
    sys.stderr.write(f"{error.prog}: error: {error}\n")
    stream = sys.stdout if "--json" in argv else None
    SummaryEmitter(stream, dry_run="--dry-run" in argv).emit(summary_fields())
    return ExitCode.USAGE


def _held(run_plan: core.RunPlan) -> list[HeldLease]:
    return [
        HeldLease(
            str(item.output_dir / item.name),
            item.resume.leased_by,
            item.resume.lease_until,
        )
        for item in run_plan.leased
        if item.resume.lease_until is not None
    ]


def _after_stale_leases(
    run_plan: core.RunPlan, replan: Callable[[], core.RunPlan]
) -> core.RunPlan:
    """Wait out the leases a killed run left on the plan's items; plan again."""
    latest = run_plan

    def read() -> list[HeldLease]:
        nonlocal latest
        latest = replan()
        return _held(latest)

    wait_for_stale_leases(_held(run_plan), read)
    return latest


def _execute(
    args: argparse.Namespace,
    flags: Mapping[str, Any],
    emitter: SummaryEmitter,
    reporter: StderrReporter,
) -> int:
    try:
        settings = load(flags.get("settings"), blocks=ext.settings_blocks())
        settings = settings.with_folders(flags.get("schemas_dir", ()))
        configure_logging(log_file=settings.log_file())
        resolution = resolve(settings, flags)
    except (SettingsError, SpecError) as exc:
        reporter.error(str(exc))
        emitter.emit(summary_fields())
        return ExitCode.USAGE
    spec = resolution.spec
    for message in condition_warnings(flags, settings.defaults, spec):
        reporter.warning(message)
    try:
        run_plan = core.plan(spec, settings, sources=resolution.sources, args=args)
        if not spec.run.dry_run:
            run_plan = _after_stale_leases(
                run_plan,
                lambda: core.plan(
                    spec, settings, sources=resolution.sources, args=args
                ),
            )
    except core.PlanError as exc:
        reporter.error(str(exc))
        emitter.emit(summary_fields(total=exc.items_total))
        return exc.exit_code
    unused = open_items_warning(flags, settings.defaults, run_plan)
    if unused is not None:
        reporter.warning(unused)
    reporter.plan(run_plan)

    skipped = len(run_plan.not_processed)
    blocked = len(run_plan.blocked)
    if not run_plan.dry_run and not run_plan.has_work:
        idle = core.idle_result(run_plan)
        reporter.held(idle)
        emitter.emit(summary_fields(skipped=skipped, blocked=blocked))
        return idle.exit_code
    try:
        ext.startup(spec, settings=settings, args=args)
    except SettingsError as exc:
        reporter.error(str(exc))
        emitter.emit(
            summary_fields(
                total=len(run_plan.to_process), skipped=skipped, blocked=blocked
            )
        )
        return ExitCode.USAGE
    if run_plan.dry_run:
        reporter.dry_run(run_plan)
        emitter.emit(dry_run_fields(run_plan))
        return ExitCode.OK

    events, progress = with_heartbeat(reporter)
    try:
        result = asyncio.run(core.run(run_plan, events, args=args))
    except core.PlanError as exc:
        reporter.error(str(exc))
        emitter.emit(
            summary_fields(total=exc.items_total, skipped=skipped, blocked=blocked)
        )
        return exc.exit_code
    if progress is not None:
        progress.run_finished()
    _report_result(run_plan, result, reporter, emitter)
    return result.exit_code


def _report_result(
    run_plan: core.RunPlan,
    result: core.RunResult,
    reporter: StderrReporter,
    emitter: SummaryEmitter,
) -> None:
    """Write the end of a run to stderr and its JSON summary line."""
    reporter.completion(result)
    fields = summary_fields(
        total=len(result.items),
        complete=result.complete,
        failed=result.failed,
        skipped=len(result.skipped),
        blocked=len(result.blocked),
        submitted=result.submitted,
        outputs=result.outputs,
        usage=result.usage,
        stopped=result.stopped,
    )
    if run_plan.spec.run.redo is None:
        reporter.incomplete(result)
    else:
        reporter.candidates(result)
        fields["candidates"] = [
            {"name": item.name, "pages": list(item.candidates)} for item in result.items
        ]
    reporter.held(result)
    stop_message = result.stop_message()
    if stop_message is not None:
        reporter.error(stop_message)
    emitter.emit(fields)


def execute(args: argparse.Namespace) -> int:
    """Run the parsed run options and return the exit code.

    Ctrl+C returns 130 and an unexpected exception returns 1; with ``--json``
    the summary line is written on every exit path, and on those two it
    holds the tokens spent until then.
    """
    configure_logging()
    flags = OPTIONS.values(args)
    emitter = SummaryEmitter(
        sys.stdout if flags.get("json") else None,
        dry_run=bool(flags.get("dry_run")),
    )
    reporter = StderrReporter()
    with collect_usage() as spent:
        try:
            return int(_execute(args, flags, emitter, reporter))
        except KeyboardInterrupt:
            reporter.error("Interrupted by the user.")
            emitter.emit(summary_fields(usage=_by_role(spent)))
            return ExitCode.INTERRUPTED
        except Exception as exc:
            logger.exception("Critical error in main execution flow: %s", exc)
            emitter.emit(summary_fields(usage=_by_role(spent)))
            return ExitCode.FAILURE


def _by_role(totals: UsageTotals) -> dict[str, Usage]:
    return {role: totals.get(role) for role in totals.roles}
