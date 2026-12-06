"""``verify-provider``: run one matrix against several endpoints, then compare."""

from __future__ import annotations

import argparse
import json
import os
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

from ...extras import extra_install_hint
from ..collectors._shared import atomic_write_text
from ..importers.artifact import ImportedArtifactError
from ..importers.vendor_verifier import read_imported_provider_check
from ..replay.tokenizer import TokenizerError
from ..workloads.matrix import (
    DECODE_MODE_AUTOREGRESSIVE,
    MatrixManifest,
    MatrixSchemaError,
)
from ..workloads.schema import ContextTier, WorkloadCategory
from ..workloads.verify import RowSelection, RowStatus
from .changepoint import (
    CHANGEPOINT_NAME,
    ChangepointError,
    build_changepoint_report,
    find_history,
    render_changepoint_text,
    write_changepoint_report,
)
from .config import VerifyProviderConfig, VerifyProviderConfigError
from .drift import (
    DRIFT_NAME,
    Alarm,
    build_drift_report,
    render_drift_text,
    write_drift_report,
)
from .report import (
    DEFAULT_ALPHA,
    DEFAULT_MARGIN,
    REPORT_NAME,
    _printable,
    build_report,
    render_text,
    write_report,
)
from .run import (
    ProviderPlan,
    credential_exposure,
    execute_verification,
    plan_verification,
    total_cost_upper_bound,
)
from .share import (
    COMMITMENT_NAME,
    DEFAULT_PRIVATE_SHARE,
    PrivateShare,
    ShareError,
    commit,
    open_share,
    smallest_p_value,
)
from .tokens import ChatTokenizer, load_chat_tokenizer

PLAN_NAME = "verify_plan.json"
_PROG = "llmtracefx-optimizer verify-provider"


def _fail(message: str) -> int:
    print(f"{_PROG}: error: {message}", file=sys.stderr)
    return 1


def _fraction(low: float, high: float, name: str) -> Any:
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{name} must be a number") from exc
        if not low < value < high:
            raise argparse.ArgumentTypeError(
                f"{name} must be between {low:g} and {high:g}, exclusive"
            )
        return value

    return parse


def _usd(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("--max-cost-usd must be a number") from exc
    if not value.is_finite() or value < 0:
        raise argparse.ArgumentTypeError("--max-cost-usd must be a number >= 0")
    return value


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        required=True,
        help="Providers file (.json, .yaml or .yml); see docs/verify-provider.md",
    )
    parser.add_argument(
        "--matrix",
        required=True,
        help="Path to a `workloads generate-matrix` manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Each provider's rows go under <output-dir>/providers/<label>/",
    )
    parser.add_argument(
        "--run-id", nargs="+", default=None, help="Select specific run_id(s)"
    )
    parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        choices=[category.value for category in WorkloadCategory],
        help="Filter selected rows by workload category",
    )
    parser.add_argument(
        "--context-tier",
        nargs="+",
        default=None,
        choices=[tier.value for tier in ContextTier],
        help="Filter selected rows by context tier",
    )


def add_verify_provider_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Register ``verify-provider`` and its subcommands on the main CLI."""
    verify: argparse.ArgumentParser = subparsers.add_parser(
        "verify-provider",
        help=(
            "Send the same matrix rows to several endpoints serving one model "
            "and report, with paired intervals, whether a candidate answers "
            "worse than the reference"
        ),
        allow_abbrev=False,
    )
    commands = verify.add_subparsers(dest="verify_provider_command", required=True)

    run = commands.add_parser(
        "run",
        help="Execute the selected rows against every provider, interleaved",
        allow_abbrev=False,
    )
    _add_common_arguments(run)
    run.add_argument(
        "--provider",
        action="append",
        default=None,
        metavar="LABEL",
        help="Run only this provider; repeat for several (default: all)",
    )
    run.add_argument(
        "--max-cost-usd",
        type=_usd,
        default=None,
        help=(
            "Refuse to start when the worst-case cost of the requests this run "
            "would send exceeds this, or cannot be bounded because a provider "
            "has no price_per_million"
        ),
    )
    run.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run rows even when a complete, hash-verified artifact set exists",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help=f"Print the plan and cost bound, write {PLAN_NAME}, send nothing",
    )
    run.set_defaults(func=_cmd_run)

    report = commands.add_parser(
        "report",
        help=f"Compare candidates with the reference offline; write {REPORT_NAME}",
        allow_abbrev=False,
    )
    _add_common_arguments(report)
    report.add_argument(
        "--alpha",
        type=_fraction(0.0, 0.5, "--alpha"),
        default=DEFAULT_ALPHA,
        help=(
            "Family-wise error rate across candidates (Bonferroni); "
            f"default {DEFAULT_ALPHA}"
        ),
    )
    report.add_argument(
        "--margin",
        type=_fraction(0.0, 1.0, "--margin"),
        default=DEFAULT_MARGIN,
        help=(
            "Largest pass-rate difference, as a fraction, still called "
            f"equivalent; choose it before the run. Default {DEFAULT_MARGIN}"
        ),
    )
    report.add_argument(
        "--tokenizer",
        default=None,
        help=(
            "Set each provider's reported prompt tokens beside this "
            "tokenizer's count of the same messages through its chat "
            "template: a Hugging Face repo id (fetched from the Hub), a "
            "tokenizer.json file, or a directory holding one and the "
            f"template. Needs the optional extra: {extra_install_hint('tokenizer')}"
        ),
    )
    report.add_argument(
        "--tokenizer-revision",
        default=None,
        help=(
            "Branch, tag or commit for a --tokenizer repo id. The resolved "
            "commit and the file hashes are recorded either way."
        ),
    )
    report.add_argument(
        "--salt-file",
        default=None,
        help=(
            f"The salt `commit` wrote for this run's {COMMITMENT_NAME}: also "
            "test whether each candidate did better, against the reference, "
            "on the public workloads than on the private ones"
        ),
    )
    report.add_argument(
        "--seed",
        type=_seed,
        default=None,
        help=(
            "Seed for the random splits drawn when a private share has too "
            "many workloads to count every split; only to reproduce a report, "
            "which records the seed it used (default: a fresh one each time)"
        ),
    )
    report.add_argument(
        "--imported",
        action="append",
        default=[],
        metavar="FILE",
        help=(
            "An imported provider check (`import k2-vendor-verifier`) to print "
            "beside the report; repeatable. It is not paired with the rows, "
            "tested, or counted in a verdict or the exit code."
        ),
    )
    report.add_argument("--json", action="store_true", help="Print the report as JSON")
    report.set_defaults(func=_cmd_report)

    commit_parser = commands.add_parser(
        "commit",
        help=(
            "Before the run, split the matrix's workloads into a public and a "
            f"private share with a salt kept private; write {COMMITMENT_NAME}"
        ),
        allow_abbrev=False,
    )
    commit_parser.add_argument(
        "--matrix",
        required=True,
        help="Path to a `workloads generate-matrix` manifest.json",
    )
    commit_parser.add_argument(
        "--output-dir",
        required=True,
        help=f"The run's --output-dir, still without rows; {COMMITMENT_NAME} goes here",
    )
    commit_parser.add_argument(
        "--salt-file",
        required=True,
        help=(
            "Where the salt is kept: created, readable by its owner only, "
            "when missing, and reused when present. Keep it private until the "
            "reveal."
        ),
    )
    commit_parser.add_argument(
        "--private-share",
        type=_fraction(0.0, 1.0, "--private-share"),
        default=DEFAULT_PRIVATE_SHARE,
        help=(
            "Fraction of the workloads kept private, rounded so both shares "
            f"have at least one; default {DEFAULT_PRIVATE_SHARE}"
        ),
    )
    commit_parser.set_defaults(func=_cmd_commit)

    drift = commands.add_parser(
        "drift",
        help=(
            "Compare each provider in this run with itself in an earlier run "
            f"of the same providers file and matrix; write {DRIFT_NAME}"
        ),
        allow_abbrev=False,
    )
    _add_common_arguments(drift)
    drift.add_argument(
        "--baseline-dir",
        required=True,
        help="The --output-dir of the earlier run to compare against",
    )
    drift.add_argument(
        "--alpha",
        type=_fraction(0.0, 0.5, "--alpha"),
        default=DEFAULT_ALPHA,
        help=(
            "Chance of a false alarm per check when no provider changed, "
            f"across every provider and both directions; default {DEFAULT_ALPHA}"
        ),
    )
    drift.add_argument(
        "--margin",
        type=_fraction(0.0, 1.0, "--margin"),
        default=DEFAULT_MARGIN,
        help=(
            "Smallest pass-rate change, as a fraction, worth an alarm; "
            f"default {DEFAULT_MARGIN}"
        ),
    )
    drift.add_argument(
        "--alarm",
        choices=[alarm.value for alarm in Alarm],
        default=Alarm.ANY.value,
        help="Exit 2 on a change in either direction (any) or only a drop (down)",
    )
    drift.add_argument("--json", action="store_true", help="Print the report as JSON")
    drift.set_defaults(func=_cmd_drift)

    changepoint = commands.add_parser(
        "changepoint",
        help=(
            "Test whether each provider's pass count changed at some point "
            "across earlier runs of the same providers file and matrix and "
            f"this one; write {CHANGEPOINT_NAME}"
        ),
        allow_abbrev=False,
    )
    _add_common_arguments(changepoint)
    changepoint.add_argument(
        "--history-dir",
        required=True,
        help=(
            "A directory holding one subdirectory per earlier run, each that "
            "run's --output-dir"
        ),
    )
    changepoint.add_argument(
        "--alpha",
        type=_fraction(0.0, 0.5, "--alpha"),
        default=DEFAULT_ALPHA,
        help=(
            "Chance of a false alarm per check when no provider changed, "
            f"across every provider and both directions; default {DEFAULT_ALPHA}"
        ),
    )
    changepoint.add_argument(
        "--alarm",
        choices=[alarm.value for alarm in Alarm],
        default=Alarm.ANY.value,
        help="Exit 2 on a change in either direction (any) or only a drop (down)",
    )
    changepoint.add_argument(
        "--seed",
        type=_seed,
        default=None,
        help=(
            "Seed for the random orders drawn when there are too many to "
            "count; only to reproduce a report, which records the seed it "
            "used (default: a fresh one each time)"
        ),
    )
    changepoint.add_argument(
        "--json", action="store_true", help="Print the report as JSON"
    )
    changepoint.set_defaults(func=_cmd_changepoint)
    return verify


def _seed(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("--seed must be an integer") from None
    if not 0 <= value < 1 << 63:
        raise argparse.ArgumentTypeError("--seed must be from 0 to 2**63 - 1")
    return value


def _selection(args: argparse.Namespace) -> RowSelection:
    # native-mtp rows are never sent over an API, so they are left out
    # rather than listed as unsupported for every provider.
    return RowSelection(
        run_ids=frozenset(args.run_id) if args.run_id else None,
        categories=frozenset(args.category) if args.category else None,
        context_tiers=frozenset(args.context_tier) if args.context_tier else None,
        decode_modes=frozenset({DECODE_MODE_AUTOREGRESSIVE}),
    )


def _load(
    args: argparse.Namespace,
) -> tuple[VerifyProviderConfig, MatrixManifest] | int:
    try:
        config = VerifyProviderConfig.from_file(args.config, environ=os.environ)
    except VerifyProviderConfigError as exc:
        return _fail(str(exc))
    exposed = credential_exposure(
        config,
        {
            "--config": str(args.config),
            "--matrix": str(args.matrix),
            "--output-dir": str(args.output_dir),
            **(
                {"--baseline-dir": str(args.baseline_dir)}
                if getattr(args, "baseline_dir", None) is not None
                else {}
            ),
            **(
                {"--history-dir": str(args.history_dir)}
                if getattr(args, "history_dir", None) is not None
                else {}
            ),
            **{
                flag: str(value)
                for flag, value in (
                    ("--tokenizer", getattr(args, "tokenizer", None)),
                    ("--tokenizer-revision", getattr(args, "tokenizer_revision", None)),
                    ("--salt-file", getattr(args, "salt_file", None)),
                )
                if value is not None
            },
        },
        environ=os.environ,
    )
    if exposed is not None:
        return _fail(
            f"a configured provider's API key appears in {exposed}; refusing "
            "because it would be written to disk"
        )
    try:
        manifest = MatrixManifest.read_json(Path(args.matrix))
    except (OSError, UnicodeError, MatrixSchemaError) as exc:
        return _fail(f"cannot load the matrix manifest: {exc}")
    return config, manifest


def _blockers(plan: ProviderPlan) -> list[str]:
    # The planner words a missing key for `workloads run-api`; here the
    # variable is named by the providers file instead.
    return [
        blocker.replace(
            "--api-key-env", f"api_key_env of provider '{plan.spec.label}'"
        ).replace(" without --dry-run", "")
        for blocker in plan.blockers
    ]


def _render_plan(plans: tuple[ProviderPlan, ...], total: Decimal | None) -> str:
    lines = [
        f"  {'provider':<28} {'send':>6} {'reuse':>6} {'unsupported':>11} "
        f"{'cost bound (USD)':>17}"
    ]
    for plan in plans:
        cost = plan.cost_upper_bound_usd
        cost_text = (
            "0" if plan.pending == 0 else "unknown" if cost is None else f"{cost:.4f}"
        )
        lines.append(
            f"  {plan.spec.label:<28} {plan.pending:>6} {plan.reusable:>6} "
            f"{plan.unsupported:>11} {cost_text:>17}"
        )
    lines.append(
        "  worst-case total: "
        + (
            "unknown (a provider has no price_per_million)"
            if total is None
            else f"{total:.4f} USD"
        )
    )
    return "\n".join(lines)


def _cost_blocker(total: Decimal | None, cap: Decimal | None) -> str | None:
    if cap is None:
        return None
    if total is None:
        return (
            "--max-cost-usd needs price_per_million for every provider with "
            "rows to send; the worst case cannot be bounded without it"
        )
    if total > cap:
        return (
            f"the worst-case cost {total:.4f} USD exceeds --max-cost-usd "
            f"{cap}; select fewer rows or providers, or raise it"
        )
    return None


def _cmd_run(args: argparse.Namespace) -> int:
    loaded = _load(args)
    if isinstance(loaded, int):
        return loaded
    config, manifest = loaded

    labels: tuple[str, ...] | None = None
    if args.provider:
        known = [spec.label for spec in config.providers]
        if any(label not in known for label in args.provider):
            return _fail(
                f"--provider must name a label from the providers file: {', '.join(known)}"
            )
        labels = tuple(dict.fromkeys(args.provider))

    matrix_path = Path(args.matrix)
    output_dir = Path(args.output_dir)
    resume = not args.no_resume
    plans = plan_verification(
        config,
        manifest,
        manifest_dir=matrix_path.parent,
        matrix_path=matrix_path,
        output_dir=output_dir,
        selection=_selection(args),
        labels=labels,
        resume=resume,
        environ=os.environ,
    )
    if not plans or not plans[0].rows:
        return _fail("no autoregressive matrix rows matched the selection filters")

    total = total_cost_upper_bound(plans)
    print(_render_plan(plans, total))
    blocked = [
        (plan.spec.label, blocker)
        for plan in plans
        if plan.pending
        for blocker in _blockers(plan)
    ]
    for label, blocker in blocked:
        print(f"  blocked: {label}: {blocker}", file=sys.stderr)
    cost_blocker = _cost_blocker(total, args.max_cost_usd)

    if args.dry_run:
        if cost_blocker:
            print(f"  blocked: {cost_blocker}", file=sys.stderr)
        document = {
            "kind": "llmtracefx.verify_provider_plan",
            "config": config.to_dict(),
            "resume": resume,
            "providers": [plan.to_dict() for plan in plans],
            "cost_upper_bound_usd": None if total is None else str(total),
            "max_cost_usd": (
                None if args.max_cost_usd is None else str(args.max_cost_usd)
            ),
        }
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                output_dir / PLAN_NAME, json.dumps(document, indent=2) + "\n"
            )
        except OSError as exc:
            return _fail(f"cannot write {PLAN_NAME}: {exc}")
        print("no network request was performed", file=sys.stderr)
        return 2 if blocked or cost_blocker else 0

    if blocked:
        return _fail("resolve the blockers above, or check them with --dry-run")
    if cost_blocker:
        return _fail(cost_blocker)

    counts: dict[str, int] = {}

    def progress(spec: Any, result: Any) -> None:
        status = result.verification.status.value
        counts[status] = counts.get(status, 0) + 1
        print(f"  {spec.label}: {result.entry.run_id}: {status}", file=sys.stderr)

    results = execute_verification(
        plans,
        manifest,
        manifest_dir=matrix_path.parent,
        matrix_path=matrix_path,
        resume=resume,
        environ=os.environ,
        on_result=progress,
    )
    print(
        "done: "
        + ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
    )
    print(
        f"next: {_PROG} report --config {args.config} --matrix {args.matrix} "
        f"--output-dir {args.output_dir}"
    )
    # A provider error is a measurement and is reported. A row that failed
    # before any request was sent produced no evidence, which is an error.
    unsent = sum(
        1
        for rows in results.values()
        for result in rows
        if result.verification.status is RowStatus.FAILED
        and result.final_record is None
    )
    return 1 if unsent else 0


def _cmd_report(args: argparse.Namespace) -> int:
    if args.tokenizer_revision is not None and args.tokenizer is None:
        return _fail("--tokenizer-revision needs --tokenizer")
    loaded = _load(args)
    if isinstance(loaded, int):
        return loaded
    config, manifest = loaded
    tokenizer: ChatTokenizer | None = None
    if args.tokenizer is not None:
        try:
            tokenizer = load_chat_tokenizer(args.tokenizer, args.tokenizer_revision)
        except TokenizerError as exc:
            return _fail(str(exc))
    imported: list[dict[str, Any]] = []
    for name in args.imported:
        try:
            check, digest = read_imported_provider_check(name)
        except ImportedArtifactError as exc:
            return _fail(f"--imported {exc}")
        imported.append(
            {
                "artifact": {"filename": Path(name).name, "sha256": digest},
                "check": check.to_dict(),
            }
        )
    matrix_path = Path(args.matrix)
    output_dir = Path(args.output_dir)
    share: PrivateShare | None = None
    try:
        if args.salt_file is not None:
            share = open_share(
                manifest,
                matrix_path=matrix_path,
                salt_path=Path(args.salt_file),
                output_dir=output_dir,
            )
        report = build_report(
            config,
            manifest,
            manifest_dir=matrix_path.parent,
            matrix_path=matrix_path,
            output_dir=output_dir,
            selection=_selection(args),
            alpha=args.alpha,
            margin=args.margin,
            tokenizer=tokenizer,
            share=share,
            seed=args.seed,
        )
    except ShareError as exc:
        return _fail(str(exc))
    if report["rows_selected"] == 0:
        return _fail("no autoregressive matrix rows matched the selection filters")
    if imported:
        report["imported_provider_checks"] = imported
    try:
        path = write_report(report, output_dir)
    except OSError as exc:
        return _fail(f"cannot write {REPORT_NAME}: {exc}")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(render_text(report))
        print(f"\nwrote {path}")
    shared = report.get("private_share", {})
    flagged = shared.get("public_better") or shared.get("public_better_coverage")
    return 2 if report["degraded"] or flagged else 0


def _cmd_commit(args: argparse.Namespace) -> int:
    matrix_path = Path(args.matrix)
    output_dir = Path(args.output_dir)
    try:
        manifest = MatrixManifest.read_json(matrix_path)
    except (OSError, UnicodeError, MatrixSchemaError) as exc:
        return _fail(f"cannot load the matrix manifest: {exc}")
    try:
        done = commit(
            manifest,
            matrix_path=matrix_path,
            salt_path=Path(args.salt_file),
            output_dir=output_dir,
            share=args.private_share,
        )
    except (ShareError, OSError) as exc:
        return _fail(str(exc))
    made = done.commitment
    print(
        f"{'kept the identical' if done.unchanged else 'wrote'} "
        f"{output_dir / COMMITMENT_NAME}"
    )
    print(
        f"{'created' if done.salt_created else 'used the existing'} salt file "
        f"{args.salt_file}"
    )
    print(
        f"private share: {made.private_workloads} of {made.workloads} workloads "
        f"({done.private_rows} of {done.rows} rows)"
    )
    print(f"commitment: {made.commitment}")
    print(
        "public workloads: "
        + ", ".join(_printable(name) for name in made.public_workloads)
    )
    print(
        "Publish the commitment now. Until the reveal, publish only the public "
        "workloads' prompts and keep the salt file, the matrix and the output "
        "directory private."
    )
    smallest = smallest_p_value(made.workloads, made.private_workloads)
    if smallest > Fraction(DEFAULT_ALPHA):
        print(
            f"{_PROG}: warning: no split of {made.workloads} workloads gives a "
            f"p-value below {float(smallest):.4g}, above alpha {DEFAULT_ALPHA} "
            "even with one candidate, so this share cannot flag a host; use a "
            "matrix with more workloads",
            file=sys.stderr,
        )
    return 0


def _cmd_drift(args: argparse.Namespace) -> int:
    loaded = _load(args)
    if isinstance(loaded, int):
        return loaded
    config, manifest = loaded
    matrix_path = Path(args.matrix)
    output_dir = Path(args.output_dir)
    baseline_dir = Path(args.baseline_dir)
    if not baseline_dir.is_dir():
        return _fail("--baseline-dir is not a directory")
    if output_dir.exists() and baseline_dir.resolve() == output_dir.resolve():
        return _fail("--baseline-dir and --output-dir must be different runs")
    report = build_drift_report(
        config,
        manifest,
        manifest_dir=matrix_path.parent,
        matrix_path=matrix_path,
        baseline_dir=baseline_dir,
        output_dir=output_dir,
        selection=_selection(args),
        alpha=args.alpha,
        margin=args.margin,
        alarm=Alarm(args.alarm),
    )
    if report["rows_selected"] == 0:
        return _fail("no autoregressive matrix rows matched the selection filters")
    try:
        path = write_drift_report(report, output_dir)
    except OSError as exc:
        return _fail(f"cannot write {DRIFT_NAME}: {exc}")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(render_drift_text(report))
        print(f"\nwrote {path}")
    if report["drifted"]:
        return 2
    if report["incomplete"]:
        print(
            f"{_PROG}: error: cannot check "
            + ", ".join(report["incomplete"])
            + "; see the problems listed above",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_changepoint(args: argparse.Namespace) -> int:
    loaded = _load(args)
    if isinstance(loaded, int):
        return loaded
    config, manifest = loaded
    matrix_path = Path(args.matrix)
    output_dir = Path(args.output_dir)
    try:
        history = find_history(Path(args.history_dir), output_dir=output_dir)
    except (ChangepointError, OSError) as exc:
        return _fail(str(exc))
    report = build_changepoint_report(
        config,
        manifest,
        manifest_dir=matrix_path.parent,
        matrix_path=matrix_path,
        output_dir=output_dir,
        history=history,
        selection=_selection(args),
        alpha=args.alpha,
        alarm=Alarm(args.alarm),
        seed=args.seed,
    )
    if report["rows_selected"] == 0:
        return _fail("no autoregressive matrix rows matched the selection filters")
    try:
        path = write_changepoint_report(report, output_dir)
    except OSError as exc:
        return _fail(f"cannot write {CHANGEPOINT_NAME}: {exc}")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(render_changepoint_text(report))
        print(f"\nwrote {path}")
    if report["changed"]:
        return 2
    if report["incomplete"]:
        print(
            f"{_PROG}: error: cannot check "
            + ", ".join(report["incomplete"])
            + "; see the problems listed above",
            file=sys.stderr,
        )
        return 1
    return 0
