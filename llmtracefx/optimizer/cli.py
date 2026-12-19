"""CLI entrypoint for the inference-optimizer foundation primitives.

Subcommands:
    manifest         Collect a CPU-only, non-sensitive environment manifest.
    run              Execute a configured experiment (warmups + measured reps).
    collect-mlx      Run one local MLX-LM inference and record normalized evidence.
    collect-api      Stream one OpenAI-compatible chat completion (e.g. Z.ai GLM)
                     and record normalized, credential-free evidence;
                     optionally bracket it with server /metrics scrapes.
    collect-ollama   Stream one request through Ollama's native API and record
                     its server timers (load, prompt eval, eval) beside
                     client-measured TTFT.
    server-metrics   Snapshot a Prometheus /metrics endpoint (vLLM, SGLang,
                     llama.cpp, legacy TGI) and diff two snapshots into window
                     evidence that refuses to attribute contaminated windows.
    export           Export a record as OTLP/JSON spans (OpenTelemetry GenAI
                     conventions) or a Chrome/Perfetto trace timeline, or
                     many records as OTLP/JSON GenAI histograms.
    gate             CI performance gate: compare candidate runs with
                     baseline runs; exit 0 pass, 1 regression, 2 inconclusive.
    native-mtp       Native Qwen MTP capability report / evidence collection.
    gpu-energy       GPU energy and power through NVML (optional `nvml`
                     extra), dcgm-exporter, or AMD amdsmi: capability
                     report and a measured window.
    instruments      Apple Instruments (xctrace) capability report, dry-run
                     plan, Metal trace recording, and trace import.
    parse-llama-cpp  Convert llama.cpp text output into a canonical ExperimentRecord.
    doctor speculative  Diagnose whether speculative decoding/MTP is a net regression.
    workloads        Generate a deterministic code/JSON/reasoning workload matrix,
                     execute selected runnable rows locally (``workloads run``) or
                     against an OpenAI-compatible API (``workloads run-api``), and
                     aggregate results (``workloads summarize``).
    tune             Offline, evidence-constrained recommendation of the best
                     verified configuration for a workload/hardware target.
    tune-report      Render a `tune` JSON report as a self-contained, portable
                     HTML file for offline inspection (no Streamlit needed).
    compare          Offline cross-system comparison of already-collected
                     evidence (local MLX vs hosted APIs), stratified by
                     comparable unit and priced from an explicit manifest.
    compare-report   Render a `compare` JSON report as a self-contained,
                     portable HTML file.
    optimize         End-to-end: execute selected matrix rows, tune the
                     resulting evidence, and render the JSON/HTML report,
                     composing the above primitives without duplicating any
                     of their logic.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Any, NoReturn, Protocol, TypeVar, cast, overload

from .collectors._shared import atomic_write_bytes, atomic_write_text
from .collectors.mlx import (
    MLXCollectionConfig,
    MLXCollectorError,
    MLXLMRuntime,
    collect_mlx,
)
from .collectors.native_mtp import (
    NativeMTPCollectionConfig,
    NativeMTPCollectorError,
    capability_report_for_target,
    collect_native_mtp,
)
from .collectors.ollama_cli import add_collect_ollama_parser
from .collectors.openai_api import (
    DEFAULT_RETAINED_EVENT_LIMIT,
    GLM_REASONING_EFFORT_LEVELS,
    MAX_TOP_LOGPROBS,
    THINKING_TYPES,
    APICollectionConfig,
    OpenAIStreamCollectorError,
    ProviderExtensions,
    ProviderRouting,
    UrllibStreamingTransport,
    _contains_credential,
    assert_credential_not_embedded,
    build_request_plan,
    collect_openai_stream,
    redact_text_for_dry_run,
)
from .collectors.stream_conformance import TIMING_RULES as STREAM_TIMING_RULES
from .collectors.stream_conformance import StreamConformance
from .compare.ab import AbInputError, compare_ab, format_ab_text
from .compare.compare import compare
from .compare.evidence import CompareEvidenceError
from .compare.explain import format_compare_report_text
from .compare.policy import ComparePolicy, ComparePolicyError
from .compare.pricing import PricingError, PricingManifest
from .compare.report import (
    CompareReport,
    CompareReportValidationError,
)
from .compare.report_html import render_compare_report_html
from .compare.speculative import DEFAULT_MIN_SPEEDUP
from .doctor.speculative import diagnose_speculative_regression
from .engine_audit.cli import add_audit_engine_parser
from .export import (
    ExportError,
    PerfettoProtoTrace,
    build_otlp_metrics,
    build_trace,
    load_metrics_runs,
    read_json_artifact,
    render_chrome_trace_json,
    render_otlp_json_line,
    render_otlp_metrics_json_line,
    render_perfetto_proto,
    render_sweep_perfetto_proto,
)
from .gate import GateInputError, evaluate_gate, load_gate_inputs
from .gpu_energy.cli import add_gpu_energy_parser
from .gpu_energy.record_power import (
    GpuEnergyEvidenceError,
    apply_gpu_energy,
    read_gpu_energy_evidence,
)
from .importers import (
    AIPERF_TOOL,
    ENGINE_OTLP_TOOLS,
    GUIDELLM_TOOL,
    LLAMA_BENCH_TOOL,
    SGLANG_BENCH_TOOL,
    SGLANG_OTLP_TOOL,
    TRTLLM_BENCH_TOOL,
    TRTLLM_OTLP_TOOL,
    VLLM_BENCH_TOOL,
    VLLM_OTLP_TOOL,
    BenchmarkImportError,
    ImportedBenchmark,
    import_aiperf_records_file,
    import_benchmark_file,
    import_engine_otlp_file,
    importer_version,
)
from .importers.vendor_verifier import (
    ImportedProviderCheck,
    import_k2_vendor_verifier,
)
from .instruments import (
    METAL_SYSTEM_TRACE_TEMPLATE,
    InstrumentsCommandError,
    InstrumentsExportError,
    InstrumentsRecordError,
    SubprocessCommandRunner,
    SubprocessProcessLauncher,
    detect_xctrace_capability,
)
from .instruments.process import InstrumentsProcessError
from .instruments.workflow import (
    DEFAULT_TABLE_SCHEMA,
    capability_exit_code,
    import_trace,
    plan_trace,
    record_trace,
)
from .load.artifact import (
    SWEEP_FILE_NAME,
    SWEEP_KIND,
    find_sweep_artifact,
    sweep_refusal,
)
from .load.backend_cli import add_backend_sweep_parsers
from .load.cli import (
    add_server_reported_arguments,
    add_sweep_api_parser,
    server_reported_extra_body,
)
from .manifest import collect_environment_manifest
from .ollama_exporter import add_ollama_exporter_parser
from .optimize_summary import (
    OPTIMIZE_SUMMARY_SCHEMA_VERSION,
    OptimizeSummary,
    OptimizeSummaryValidationError,
    OverallStatus,
    PhaseName,
    PhaseReport,
    PhaseStatus,
    RecommendedCandidate,
    RowStatusCounts,
)
from .parsers.llama_cpp import LlamaCppParseError, build_experiment_record
from .replay.cli import add_replay_parser
from .result_bundle import add_export_bundle_parser, add_verify_parser
from .runner import ExperimentRunner, RunnerConfig, RunnerConfigError
from .schema import (
    CommandInfo,
    EngineConfigInfo,
    ExperimentRecord,
    ModelInfo,
    PlatformInfo,
    RepetitionInfo,
    SchemaValidationError,
    utc_now_iso,
)
from .server_metrics import (
    RUNTIME_CHOICES,
    RUNTIME_HELP,
    TGI_LEGACY_NOTE,
    ServerMetricsError,
    ServerMetricsSnapshot,
    attach_worker_evidence,
    capture_settled_after,
    capture_snapshot,
    detect_runtime,
    diff_snapshots,
    validate_metrics_url,
    write_evidence,
)
from .server_metrics.diff import EVIDENCE_KIND
from .tune.explain import format_report_text
from .tune.loader import TuneInputError
from .tune.policy import TunePolicy, TunePolicyError
from .tune.report import GroupOutcome, TuneReport, TuneReportValidationError
from .tune.report_html import render_tune_report_html
from .tune.tuner import tune
from .verify_provider.cli import add_verify_provider_parser
from .workloads.aggregate import summarize_results, write_summary
from .workloads.api_budget import BudgetError, BudgetGate, BudgetPlan
from .workloads.api_profiles import (
    API_PROFILES,
    PROFILE_NAMES,
    APIProfile,
    APIProfileError,
    profile_by_name,
)
from .workloads.api_verify import (
    DEFAULT_MAX_STREAM_EVENTS,
    APIBinding,
    APIVerifyError,
    plan_selected_api_rows,
    render_plan_document,
    run_selected_api_rows,
)
from .workloads.catalog import WORKLOADS
from .workloads.engine_probe import (
    ENGINE_PROBES,
    EngineConfigError,
    capture_engine_config,
    describe_engine_capture,
    load_engine_config,
)
from .workloads.evaluators import evaluate_workload
from .workloads.matrix import (
    DECODE_MODE_AUTOREGRESSIVE,
    DECODE_MODE_NATIVE_MTP,
    MatrixManifest,
    MatrixSchemaError,
    generate_matrix,
    write_matrix,
)
from .workloads.packs import (
    WorkloadPack,
    WorkloadPackError,
    load_workload_pack,
    resolve_workload,
    workload_source,
)
from .workloads.schema import ContextTier, WorkloadCategory, WorkloadSchemaError
from .workloads.verify import (
    RowPlan,
    RowSelection,
    RowStatus,
    RunBinding,
    VerifyError,
    plan_selected_rows,
    run_selected_rows,
    select_entries,
)


def _platform_from_manifest(*, accelerator: str | None = None) -> PlatformInfo:
    manifest = collect_environment_manifest()
    return PlatformInfo(
        os_name=manifest.os_name,
        os_version=manifest.os_release,
        architecture=manifest.architecture,
        cpu_cores=manifest.cpu_count,
        total_memory_gb=manifest.total_memory_gb,
        accelerator=accelerator,
    )


def _cmd_manifest(args: argparse.Namespace) -> int:
    manifest = collect_environment_manifest()
    text = manifest.to_json()
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"Environment manifest written to {args.output}")
    else:
        print(text)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        config = RunnerConfig.from_file(args.config)
    except RunnerConfigError as exc:
        print(f"Invalid runner config: {exc}", file=sys.stderr)
        return 1

    runner = ExperimentRunner(config)
    results = runner.run(resume=not args.no_resume)
    succeeded = sum(1 for result in results if result.succeeded)
    print(
        f"Completed {succeeded}/{len(results)} measured repetitions for '{config.run_id}'"
    )
    print(f"Artifacts written to {config.results_dir}")
    return 0 if succeeded == len(results) else 1


def _collect_mlx_argv(args: argparse.Namespace) -> tuple[str, ...]:
    invocation = getattr(args, "_invocation", None)
    if invocation is not None:
        return tuple(invocation)

    reconstructed = [
        "llmtracefx-optimizer",
        "collect-mlx",
        "--run-id",
        args.run_id,
        "--model-path",
        args.model_path,
        "--model-id",
        args.model_id,
        "--prompt-file",
        args.prompt_file,
        "--output-dir",
        args.output_dir,
        "--max-tokens",
        str(args.max_tokens),
        "--seed",
        str(args.seed),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--num-draft-tokens",
        str(args.num_draft_tokens),
    ]
    for flag, value in (
        ("--model-revision", args.model_revision),
        ("--tokenizer-revision", args.tokenizer_revision),
        ("--quantization", args.quantization),
        ("--accelerator", args.accelerator),
        ("--draft-model-path", args.draft_model_path),
    ):
        if value is not None:
            reconstructed.extend((flag, value))
    return tuple(reconstructed)


def _cmd_collect_mlx(args: argparse.Namespace) -> int:
    try:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        config = MLXCollectionConfig(
            run_id=args.run_id,
            model_path=Path(args.model_path),
            model_id=args.model_id,
            prompt=prompt,
            output_dir=Path(args.output_dir),
            command_argv=_collect_mlx_argv(args),
            max_tokens=args.max_tokens,
            seed=args.seed,
            temperature=args.temperature,
            top_p=args.top_p,
            model_revision=args.model_revision,
            tokenizer_revision=args.tokenizer_revision,
            quantization=args.quantization,
            accelerator=args.accelerator,
            draft_model_path=(
                Path(args.draft_model_path) if args.draft_model_path else None
            ),
            num_draft_tokens=args.num_draft_tokens,
        )
        runtime = MLXLMRuntime()
        configure_sampling = getattr(runtime, "configure_sampling", None)
        if configure_sampling is not None:
            configure_sampling(
                temperature=args.temperature,
                top_p=args.top_p,
            )
        elif args.temperature != 0.0 or args.top_p != 1.0:
            raise MLXCollectorError(
                "the selected MLX runtime cannot apply non-default sampling"
            )
        result = collect_mlx(config, runtime=runtime)
    except (OSError, UnicodeError, MLXCollectorError) as exc:
        print(f"Failed to collect MLX evidence: {exc}", file=sys.stderr)
        return 1

    record_path = config.output_dir / "record.json"
    print(f"MLX experiment record written to {record_path}")
    if result.record.outcome.success:
        return 0
    error_message = (
        result.record.error.message
        if result.record.error is not None
        else "unknown runtime failure"
    )
    print(f"MLX inference failed: {error_message}", file=sys.stderr)
    return 1


def _collect_api_argv(args: argparse.Namespace) -> tuple[str, ...]:
    """Rebuild a credential-free, fully explicit invocation for the record.

    The real ``sys.argv`` is deliberately not reused here. Reconstructing
    the command resolves every default (so the record states which
    environment variable held the credential instead of relying on the
    default at replay time) and guarantees that nothing the caller typed
    can reach an artifact.
    """
    reconstructed = [
        "llmtracefx-optimizer",
        "collect-api",
        "--run-id",
        args.run_id,
        "--provider",
        args.provider,
        "--endpoint",
        args.endpoint,
        "--model-id",
        args.model_id,
        "--prompt-file",
        args.prompt_file,
        "--output-dir",
        args.output_dir,
        "--api-key-env",
        args.api_key_env,
        "--request-timeout",
        str(args.request_timeout),
        "--retained-event-limit",
        str(args.retained_event_limit),
    ]
    for flag, value in (
        ("--model-revision", args.model_revision),
        ("--system-prompt-file", args.system_prompt_file),
        ("--max-output-tokens", args.max_output_tokens),
        ("--temperature", args.temperature),
        ("--top-p", args.top_p),
        ("--seed", args.seed),
        ("--reasoning-effort", args.reasoning_effort),
        ("--thinking", args.thinking),
        ("--clear-thinking", args.clear_thinking),
        ("--provider-request-id", args.provider_request_id),
    ):
        if value is not None:
            reconstructed.extend((flag, str(value)))
    if args.trtllm_return_metrics:
        reconstructed.append("--trtllm-return-metrics")
    if args.sglang_return_details:
        reconstructed.append("--sglang-return-details")
    if args.dry_run:
        reconstructed.append("--dry-run")
    return tuple(reconstructed)


def _api_collection_config(args: argparse.Namespace) -> APICollectionConfig:
    system_prompt = (
        Path(args.system_prompt_file).read_text(encoding="utf-8")
        if args.system_prompt_file
        else None
    )
    return APICollectionConfig(
        run_id=args.run_id,
        provider=args.provider,
        endpoint=args.endpoint,
        model_id=args.model_id,
        prompt=Path(args.prompt_file).read_text(encoding="utf-8"),
        output_dir=Path(args.output_dir),
        command_argv=_collect_api_argv(args),
        credential_env_var=args.api_key_env,
        system_prompt=system_prompt,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        request_timeout_seconds=args.request_timeout,
        retained_event_limit=args.retained_event_limit,
        extensions=ProviderExtensions(
            reasoning_effort=args.reasoning_effort,
            thinking_type=args.thinking,
            clear_thinking=(
                None if args.clear_thinking is None else args.clear_thinking == "true"
            ),
            provider_request_id=args.provider_request_id,
        ),
        model_revision=args.model_revision,
        trtllm_return_metrics=args.trtllm_return_metrics,
        extra_body=server_reported_extra_body(args),
    )


def _api_detail(args: argparse.Namespace, exc: BaseException) -> str:
    """Render a collector diagnostic with no caller-supplied value in it.

    Two independent scrubs, because they cover different gaps. The
    credential scrub catches a key that reached the message through the
    endpoint, and it is keyed on the resolved environment value, so it does
    nothing when the caller put the credential in the ``--api-key-env``
    name slot and no such variable exists. The argv scrub covers exactly
    that case, because it replaces every token the caller supplied
    regardless of whether it names anything.
    """
    return _scrubbed_detail(args.api_key_env, exc)


def _scrubbed_detail(env_var: str | None, exc: BaseException) -> str:
    """The shared implementation behind every API-facing diagnostic."""
    credential = os.environ.get(env_var, "").strip() if env_var else ""
    return _scrub_argv_values(redact_text_for_dry_run(str(exc), credential or None))


def _cmd_collect_api(args: argparse.Namespace) -> int:
    try:
        config = _api_collection_config(args)
    except (OSError, UnicodeError, OpenAIStreamCollectorError) as exc:
        # Config failure is the most likely moment for a key pasted into the
        # endpoint to surface, so the diagnostic is scrubbed before it is
        # printed even though no request was attempted.
        print(
            f"Failed to configure API collection: {_api_detail(args, exc)}",
            file=sys.stderr,
        )
        return 1

    if args.server_metrics_worker_url is not None and args.server_metrics_url is None:
        print(
            "Failed to configure API collection: --server-metrics-worker-url "
            "needs --server-metrics-url for the Dynamo frontend",
            file=sys.stderr,
        )
        return 1
    try:
        metrics_url = (
            None
            if args.server_metrics_url is None
            else validate_metrics_url(args.server_metrics_url)
        )
        worker_url = (
            None
            if args.server_metrics_worker_url is None
            else validate_metrics_url(args.server_metrics_worker_url)
        )
    except ServerMetricsError as exc:
        print(
            f"Failed to configure API collection: {_api_detail(args, exc)}",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        credential = os.environ.get(config.credential_env_var, "")
        try:
            assert_credential_not_embedded(config, os.environ)
        except OpenAIStreamCollectorError as exc:
            print(
                f"Failed to configure API collection: {_api_detail(args, exc)}",
                file=sys.stderr,
            )
            return 1
        plan = build_request_plan(config, environ=os.environ)
        payload = {
            "dry_run": True,
            "network_request_performed": False,
            # The plan decides what may be written down. A name the
            # environment does not define was never proven to be a name and
            # may be the credential, so the plan masks it and the payload
            # follows rather than reaching around it to the raw config.
            "credential_env_var": plan.credential_env_var,
            "credential_env_var_present": bool(credential.strip()),
            "plan": plan.to_dict(),
        }
        if metrics_url is not None:
            payload["server_metrics_url"] = metrics_url
        if worker_url is not None:
            payload["server_metrics_worker_url"] = worker_url
        text = json.dumps(payload, indent=2, allow_nan=False)
        # Defence in depth behind the check above: the rendered document is
        # scrubbed rather than trusting every field to have been sanitized
        # individually.
        text = redact_text_for_dry_run(text, credential.strip() or None)
        try:
            atomic_write_text(config.output_dir / "request_plan.json", text + "\n")
        except OSError as exc:
            print(
                f"Failed to write request plan: {_api_detail(args, exc)}",
                file=sys.stderr,
            )
            return 1
        print(text)
        return 0

    evidence_path = config.output_dir / SERVER_METRICS_EVIDENCE_NAME
    try:
        # A file left by an earlier run of this directory must not be read
        # as describing this one.
        evidence_path.unlink(missing_ok=True)
    except OSError as exc:
        print(
            f"Failed to remove stale {SERVER_METRICS_EVIDENCE_NAME}: "
            f"{_api_detail(args, exc)}",
            file=sys.stderr,
        )
        return 1
    before = None
    worker_before = None
    if metrics_url is not None:
        try:
            before = capture_snapshot(metrics_url)
            if worker_url is not None:
                _check_dynamo_pair(before, args.server_metrics_runtime, frontend=True)
                worker_before = capture_snapshot(worker_url)
                _check_dynamo_pair(
                    worker_before, args.server_metrics_worker_runtime, frontend=False
                )
        except ServerMetricsError as exc:
            print(
                "Failed to capture server metrics before the request: "
                f"{_api_detail(args, exc)}",
                file=sys.stderr,
            )
            return 1

    try:
        result = collect_openai_stream(config, transport=UrllibStreamingTransport())
    except (OSError, OpenAIStreamCollectorError) as exc:
        print(
            f"Failed to collect API evidence: {_api_detail(args, exc)}", file=sys.stderr
        )
        return 1

    metrics_status = 0
    if before is not None and metrics_url is not None:
        metrics_status = _record_server_metrics_window(
            args,
            before,
            metrics_url,
            evidence_path,
            worker=(
                None
                if worker_before is None or worker_url is None
                else (worker_before, worker_url)
            ),
        )

    _print_stream_findings(result.evidence.stream_conformance)
    if result.record.outcome.success:
        print(f"API experiment record written to {config.output_dir / 'record.json'}")
        return metrics_status
    failure = result.evidence.failure
    detail = (
        "unknown failure"
        if failure is None
        else f"{failure.category}: {failure.message}"
    )
    print(f"API collection failed: {_scrub_argv_values(detail)}", file=sys.stderr)
    return 1


def _print_stream_findings(conformance: StreamConformance | None) -> None:
    """Warn about tripped stream rules. The messages hold no caller text."""
    if conformance is None:
        return
    for finding in conformance.findings:
        effect = (
            "compare leaves this run's time-to-first-token out"
            if finding.rule in STREAM_TIMING_RULES
            else "the run is inconclusive"
        )
        print(
            f"Stream conformance {finding.rule} ({effect}): {finding.message}",
            file=sys.stderr,
        )


SERVER_METRICS_EVIDENCE_NAME = "server_metrics_evidence.json"
WORKER_RUNTIME_CHOICES = tuple(c for c in RUNTIME_CHOICES if c != "dynamo")


def _check_dynamo_pair(
    snapshot: ServerMetricsSnapshot, runtime: str, *, frontend: bool
) -> None:
    """Refuse a frontend and worker pair before any request is sent."""
    resolved = detect_runtime(snapshot.families) if runtime == "auto" else runtime
    if frontend and resolved != "dynamo":
        raise ServerMetricsError(
            "--server-metrics-worker-url needs a Dynamo frontend at "
            f"--server-metrics-url, which was read as {resolved!r}"
        )
    if not frontend and resolved == "dynamo":
        raise ServerMetricsError(
            "--server-metrics-worker-url serves Dynamo frontend metrics; use "
            "the worker's DYN_SYSTEM_PORT /metrics"
        )


def _worker_summary(evidence: dict[str, object]) -> list[str]:
    worker = cast(dict[str, object] | None, evidence.get("worker"))
    if worker is None:
        return []
    return [f"Worker window ({worker['endpoint']}):"] + [
        f"  {line}" for line in _server_metrics_summary(worker)
    ]


def _server_metrics_summary(evidence: dict[str, object]) -> list[str]:
    attribution = cast(dict[str, object], evidence["attribution"])
    lines = [
        f"Server runtime: {evidence['runtime']} ({evidence['runtime_detection']})",
        f"Attribution: {attribution['status']}: {attribution['reason']}",
    ]
    highlights = cast(dict[str, dict[str, object]], evidence["highlights"])
    for key in sorted(highlights):
        entry = highlights[key]
        value = cast(float, entry["value"])
        lines.append(
            f"  {key}: {value:.6g} {entry['unit']} "
            f"[{entry['provenance']}, {entry['statistic']}]"
        )
        breakdown = cast(dict[str, dict[str, float]], entry.get("breakdown") or {})
        for label, split in breakdown.items():
            if not split:
                continue
            parts = ", ".join(f"{k or '(none)'}={v:.6g}" for k, v in split.items())
            lines.append(f"    by {label}: {parts}")
    if not highlights and evidence.get("highlights_withheld_reason"):
        lines.append("  Highlights withheld; raw deltas are still in the evidence.")
    speculative = cast(dict[str, Any] | None, evidence.get("speculative"))
    if speculative is not None and speculative["status"] != "unsupported":
        lines.append(f"Speculative decoding: {speculative['status']}")
        for key in ("acceptance_rate", "acceptance_length"):
            derived = speculative.get(key)
            if derived is not None:
                lines.append(
                    f"  {key}: {derived['value']:.6g} {derived['unit']} "
                    f"[{derived['provenance']}, {derived['source']}]"
                )
        if speculative["status"] != "measured":
            lines.append(f"  {speculative['reason']}")
    kv_usage = cast(dict[str, dict[str, object]], evidence.get("kv_usage") or {})
    if kv_usage:
        lines.append("KV usage (point samples at each scrape, not attributed):")
    for key in sorted(kv_usage):
        entry = kv_usage[key]
        lines.append(
            f"  {key}: {_point_text(entry['before'])} -> "
            f"{_point_text(entry['after'])} {entry['unit']}"
        )
    return lines


def _point_text(sample: object) -> str:
    if not isinstance(sample, dict):
        return "absent"
    if "value" in sample:
        return f"{sample['value']}"
    if "min" in sample:
        return f"{sample['min']}..{sample['max']} over {sample['series']} series"
    return "no samples"


def _record_server_metrics_window(
    args: argparse.Namespace,
    before: ServerMetricsSnapshot,
    metrics_url: str,
    evidence_path: Path,
    *,
    worker: tuple[ServerMetricsSnapshot, str] | None = None,
) -> int:
    """Close the scrape window opened before an API request; 0 on success."""
    try:
        after = capture_settled_after(
            before,
            metrics_url,
            expected_requests=1,
            runtime=args.server_metrics_runtime,
            settle_timeout_seconds=args.server_metrics_settle_timeout,
        )
        evidence = diff_snapshots(
            before,
            after,
            expected_requests=1,
            runtime=args.server_metrics_runtime,
            assume_isolated=args.server_metrics_assume_isolated,
        )
        if worker is not None:
            worker_before, worker_url = worker
            worker_after = capture_settled_after(
                worker_before,
                worker_url,
                expected_requests=1,
                runtime=args.server_metrics_worker_runtime,
                settle_timeout_seconds=args.server_metrics_settle_timeout,
            )
            evidence = attach_worker_evidence(
                evidence,
                diff_snapshots(
                    worker_before,
                    worker_after,
                    expected_requests=1,
                    runtime=args.server_metrics_worker_runtime,
                    assume_isolated=args.server_metrics_assume_isolated,
                ),
            )
        write_evidence(evidence, evidence_path)
    except (OSError, ServerMetricsError, ValueError) as exc:
        print(
            "API evidence was written, but the server metrics window could not "
            f"be recorded: {_api_detail(args, exc)}",
            file=sys.stderr,
        )
        return 1
    for line in [*_server_metrics_summary(evidence), *_worker_summary(evidence)]:
        print(line)
    print(f"Server metrics evidence written to {evidence_path}")
    return 0


def _cmd_server_metrics_snapshot(args: argparse.Namespace) -> int:
    try:
        snapshot = capture_snapshot(args.url, timeout_seconds=args.timeout)
        snapshot.write_json(Path(args.output))
    except (OSError, ServerMetricsError) as exc:
        print(f"Failed to snapshot server metrics: {exc}", file=sys.stderr)
        return 1
    print(
        f"Captured {len(snapshot.families)} metric families "
        f"({snapshot.body_bytes} bytes) from {snapshot.endpoint} "
        f"at {snapshot.captured_at}"
    )
    print(f"Snapshot written to {args.output}")
    return 0


def _cmd_server_metrics_diff(args: argparse.Namespace) -> int:
    if args.expected_requests < 1:
        print("--expected-requests must be at least 1", file=sys.stderr)
        return 1
    if (args.worker_before is None) != (args.worker_after is None):
        print("--worker-before and --worker-after go together", file=sys.stderr)
        return 1
    try:
        before = ServerMetricsSnapshot.read_json(Path(args.before))
        after = ServerMetricsSnapshot.read_json(Path(args.after))
        evidence = diff_snapshots(
            before,
            after,
            expected_requests=args.expected_requests,
            runtime=args.runtime,
            assume_isolated=args.assume_isolated,
        )
        if args.worker_before is not None:
            evidence = attach_worker_evidence(
                evidence,
                diff_snapshots(
                    ServerMetricsSnapshot.read_json(Path(args.worker_before)),
                    ServerMetricsSnapshot.read_json(Path(args.worker_after)),
                    expected_requests=args.expected_requests,
                    runtime=args.worker_runtime,
                    assume_isolated=args.assume_isolated,
                ),
            )
        if args.output is not None:
            write_evidence(evidence, Path(args.output))
    except (OSError, ServerMetricsError, ValueError) as exc:
        print(f"Failed to diff server metrics: {exc}", file=sys.stderr)
        return 1
    for line in [*_server_metrics_summary(evidence), *_worker_summary(evidence)]:
        print(line)
    if args.output is not None:
        print(f"Server metrics evidence written to {args.output}")
    if evidence["runtime"] == "tgi":
        print(f"Note: {TGI_LEGACY_NOTE}", file=sys.stderr)
    windows = [evidence, *([evidence["worker"]] if "worker" in evidence else [])]
    attributable = all(
        cast(dict[str, object], window["attribution"])["attributable"]
        for window in windows
    )
    return 0 if attributable else 2


def _cmd_export(args: argparse.Namespace) -> int:
    if args.export_command == "perfetto-proto" and args.sweep is not None:
        return _cmd_export_sweep_proto(args)
    for given in (args.record, args.api_evidence, args.server_metrics, args.gpu_energy):
        sweep = None if given is None else find_sweep_artifact(Path(given))
        if sweep is not None:
            print(f"Cannot export: {sweep_refusal(sweep)}", file=sys.stderr)
            return 1
    try:
        record = ExperimentRecord.read_json(args.record)
        if args.gpu_energy is not None:
            record = apply_gpu_energy(record, Path(args.gpu_energy))
        api_evidence = (
            None
            if args.api_evidence is None
            else read_json_artifact(Path(args.api_evidence))
        )
        server_evidence = (
            None
            if args.server_metrics is None
            else read_json_artifact(Path(args.server_metrics))
        )
        model = build_trace(
            record,
            api_evidence=api_evidence,
            server_evidence=server_evidence,
            include_paths=args.include_paths,
        )
        if args.export_command == "perfetto-proto":
            trace = render_perfetto_proto(
                model,
                gpu_energy=(
                    None
                    if args.gpu_energy is None
                    else read_gpu_energy_evidence(Path(args.gpu_energy))[0]
                ),
                run_window=(
                    None
                    if record.ended_at is None
                    else (record.started_at, record.ended_at)
                ),
            )
    except (SchemaValidationError, ExportError, GpuEnergyEvidenceError) as exc:
        print(f"Cannot export {args.record}: {exc}", file=sys.stderr)
        return 1
    if record.power.source is not None and record.power.source.refused_reason:
        print(f"GPU energy not used: {record.power.source.refused_reason}")
    if args.export_command == "perfetto-proto":
        if not _write_proto_trace(args, trace):
            return 1
        if not args.include_paths:
            print("Local model paths were reduced to basenames; see --include-paths.")
        return 0
    if args.export_command == "otlp":
        text = render_otlp_json_line(model)
        label = "OTLP/JSON trace"
    else:
        text = render_chrome_trace_json(model)
        label = "Chrome/Perfetto trace"
    try:
        atomic_write_text(Path(args.output), text)
    except OSError as exc:
        print(f"Could not write {label} to {args.output}: {exc}", file=sys.stderr)
        return 1
    print(f"{label} with {len(model.spans)} spans written to {args.output}")
    if not args.include_paths:
        print("Local model paths were reduced to basenames; see --include-paths.")
    return 0


def _write_proto_trace(args: argparse.Namespace, trace: PerfettoProtoTrace) -> bool:
    for note in trace.notes:
        print(f"Not exported: {note}")
    try:
        atomic_write_bytes(Path(args.output), trace.data)
    except OSError as exc:
        print(
            f"Could not write Perfetto protobuf trace to {args.output}: {exc}",
            file=sys.stderr,
        )
        return False
    print(
        f"Perfetto protobuf trace with {trace.slices} slices, "
        f"{trace.counter_tracks} counter tracks and {trace.flows} flows "
        f"written to {args.output}"
    )
    return True


def _cmd_export_sweep_proto(args: argparse.Namespace) -> int:
    for flag, given in (
        ("--api-evidence", args.api_evidence),
        ("--server-metrics", args.server_metrics),
    ):
        if given is not None:
            print(f"Cannot export: {flag} applies to --record", file=sys.stderr)
            return 1
    sweep_path = Path(args.sweep)
    if sweep_path.is_dir():
        sweep_path = sweep_path / SWEEP_FILE_NAME
    try:
        sweep = read_json_artifact(sweep_path, expected_kind=SWEEP_KIND)
        gpu_energy = (
            None
            if args.gpu_energy is None
            else read_gpu_energy_evidence(Path(args.gpu_energy))[0]
        )
        trace = render_sweep_perfetto_proto(sweep, gpu_energy=gpu_energy)
    except (ExportError, GpuEnergyEvidenceError) as exc:
        print(f"Cannot export {sweep_path}: {exc}", file=sys.stderr)
        return 1
    return 0 if _write_proto_trace(args, trace) else 1


def _cmd_export_metrics(args: argparse.Namespace) -> int:
    for given in args.inputs:
        sweep = find_sweep_artifact(Path(given))
        if sweep is not None:
            print(f"Cannot export metrics: {sweep_refusal(sweep)}", file=sys.stderr)
            return 1
    try:
        export = build_otlp_metrics(
            load_metrics_runs(args.inputs), include_paths=args.include_paths
        )
    except (SchemaValidationError, ExportError) as exc:
        print(f"Cannot export metrics: {exc}", file=sys.stderr)
        return 1
    for note in export.notes:
        print(f"Not exported: {note}")
    if export.observation_count == 0:
        print("Nothing to export: no run measured any GenAI metric", file=sys.stderr)
        return 1
    try:
        atomic_write_text(Path(args.output), render_otlp_metrics_json_line(export))
    except OSError as exc:
        print(
            f"Could not write OTLP/JSON metrics to {args.output}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(
        f"OTLP/JSON metrics with {export.observation_count} observations from "
        f"{len(export.exported_run_ids)} runs written to {args.output}"
    )
    return 0


def _cmd_export_benchmark_report(args: argparse.Namespace) -> int:
    from .export.benchmark_report import (
        build_benchmark_reports,
        read_sweep,
        render_report,
    )

    source = Path(args.sweep)
    try:
        built = build_benchmark_reports(read_sweep(source), source=source)
    except ExportError as exc:
        print(f"Cannot export a Benchmark Report: {exc}", file=sys.stderr)
        return 1
    output_dir = Path(args.output_dir)
    existing = sorted(output_dir.glob("benchmark_report_v0_2_p*.json"))
    if existing:
        print(
            f"{output_dir} already holds Benchmark Reports ({existing[0].name}); "
            "use a new --output-dir so reports from different sweeps do not mix",
            file=sys.stderr,
        )
        return 1
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        for point in built.points:
            atomic_write_text(output_dir / point.file_name, render_report(point.report))
    except OSError as exc:
        print(
            f"Could not write Benchmark Reports to {output_dir}: {exc}",
            file=sys.stderr,
        )
        return 1
    for note in built.notes:
        print(f"Note: {note}")
    print(
        f"{len(built.points)} Benchmark Report v0.2 files (one per sweep point) "
        f"written to {output_dir}"
    )
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    try:
        baseline = load_gate_inputs(args.baseline)
        candidate = load_gate_inputs(args.candidate)
        report = evaluate_gate(
            baseline,
            candidate,
            metric=args.metric,
            max_regression=args.max_regression,
            min_repetitions=args.min_repetitions,
        )
    except (GateInputError, ValueError) as exc:
        print(f"gate: {exc}", file=sys.stderr)
        return 2
    print(f"{report.verdict.value}: {report.reason}")
    for item in report.excluded:
        print(f"  excluded {item}")
    try:
        if args.output is not None:
            report.write_json(Path(args.output))
        if args.summary_markdown is not None:
            with open(args.summary_markdown, "a", encoding="utf-8") as handle:
                handle.write(report.to_markdown())
    except OSError as exc:
        print(f"gate: could not write report: {exc}", file=sys.stderr)
        return 2
    return report.exit_code


def _import_summary(imported: ImportedBenchmark) -> str:
    lines = [
        f"imported {imported.source.filename} from {imported.source.tool}"
        f" {imported.source.tool_version or '(version not recorded)'}"
        f" sha256 {imported.source.sha256[:12]}; model {imported.model_id}",
    ]
    if imported.source.companion_filename is not None:
        lines.append(
            f"  computed by LLMTraceFX from the per-request records; summary "
            f"{imported.source.companion_filename} sha256 "
            f"{(imported.source.companion_sha256 or '')[:12]}"
        )
    for name, metric in imported.metrics.items():
        count = "" if metric.sample_count is None else f" (n={metric.sample_count})"
        lines.append(f"  {name} [{metric.unit}]: {', '.join(metric.stats)}{count}")
    if imported.load_unresolved:
        lines.append(
            "  load settings unresolved (the gate will not use this file): "
            + ", ".join(imported.load_unresolved)
        )
    for name, reason in imported.unresolved.items():
        lines.append(f"  {name} unresolved: {reason}")
    if "failed_requests" not in imported.totals:
        lines.append("  failed request count unknown (the gate will not use this file)")
    if imported.conformance is not None:
        for finding in imported.conformance.findings:
            lines.append(
                f"  conformance {finding.rule} (the gate will not use this file): "
                f"{finding.message}"
            )
        if imported.conformance.rules_checked and not imported.conformance.findings:
            lines.append(
                "  conformance passed: " + ", ".join(imported.conformance.rules_checked)
            )
    if imported.unmapped_keys:
        lines.append(f"  not imported: {', '.join(imported.unmapped_keys)}")
    return "\n".join(lines)


def _cmd_import(args: argparse.Namespace) -> int:
    tool = {
        "vllm-bench": VLLM_BENCH_TOOL,
        "aiperf": AIPERF_TOOL,
        "guidellm": GUIDELLM_TOOL,
        "sglang-bench": SGLANG_BENCH_TOOL,
        "trtllm-bench": TRTLLM_BENCH_TOOL,
        "llama-bench": LLAMA_BENCH_TOOL,
        "vllm-otlp": VLLM_OTLP_TOOL,
        "sglang-otlp": SGLANG_OTLP_TOOL,
        "trtllm-otlp": TRTLLM_OTLP_TOOL,
    }[args.import_command]
    source = Path(args.source)
    records = getattr(args, "records", None)
    slo = {
        name: value
        for name in ("ttft_ms", "tpot_ms", "e2e_ms")
        if (value := getattr(args, f"slo_{name}", None)) is not None
    }
    try:
        if slo and records is None:
            raise BenchmarkImportError(
                "--slo-* targets need --records; goodput is computed from "
                "per-request records"
            )
        inputs = [source] if records is None else [source, Path(records)]
        if args.output is not None and any(
            Path(args.output).resolve() == path.resolve() for path in inputs
        ):
            raise BenchmarkImportError("--output must not overwrite an input file")
        if tool in ENGINE_OTLP_TOOLS:
            imported = import_engine_otlp_file(
                source,
                tool,
                model=getattr(args, "model", None),
                first_token_timed=getattr(args, "first_token_timed", False),
            )
        elif records is None:
            imported = import_benchmark_file(
                source,
                tool,
                benchmark=getattr(args, "benchmark", None),
                concurrency=getattr(args, "concurrency", None),
            )
        else:
            imported = import_aiperf_records_file(source, records, slo=slo)
    except BenchmarkImportError as exc:
        print(f"import: {exc}", file=sys.stderr)
        return 2
    text = imported.to_json()
    if args.output is None:
        sys.stdout.write(text)
        print(_import_summary(imported), file=sys.stderr)
        return 0
    try:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(output, text)
    except OSError as exc:
        print(f"import: could not write {args.output}: {exc}", file=sys.stderr)
        return 1
    print(_import_summary(imported))
    print(f"written to {args.output}")
    return 0


def _provider_check_summary(check: ImportedProviderCheck) -> str:
    counts = check.counts
    accuracy = check.schema_accuracy
    lines = [
        f"imported {check.tool} results for provider {check.provider}, model "
        f"{check.model}: {counts['requests']} requests, "
        f"{counts['failure_count']} failed, {counts['finish_tool_calls']} "
        "tool-call answers, schema accuracy "
        + ("n/a" if accuracy is None else f"{accuracy:.2%}"),
        f"  completeness: {check.completeness}",
    ]
    if check.reference is not None:
        f1 = check.reference.metrics["tool_call_f1"]
        lines.append(
            f"  against {check.reference.model}: "
            f"{check.reference.compared_pairs} pairs compared, tool-call F1 "
            + ("n/a" if f1 is None else f"{f1:.2%}")
        )
    return "\n".join(lines)


def _cmd_import_vendor_verifier(args: argparse.Namespace) -> int:
    inputs = [
        Path(path)
        for path in (args.source, args.summary, args.reference)
        if path is not None
    ]
    try:
        if args.output is not None and any(
            Path(args.output).resolve() == path.resolve() for path in inputs
        ):
            raise BenchmarkImportError("--output must not overwrite an input file")
        check = import_k2_vendor_verifier(
            args.source,
            provider=args.provider,
            summary=args.summary,
            reference=args.reference,
            importer_version=importer_version(),
        )
    except BenchmarkImportError as exc:
        print(f"import: {exc}", file=sys.stderr)
        return 2
    text = check.to_json()
    if args.output is None:
        sys.stdout.write(text)
        print(_provider_check_summary(check), file=sys.stderr)
        return 0
    try:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(output, text)
    except OSError as exc:
        print(f"import: could not write {args.output}: {exc}", file=sys.stderr)
        return 1
    print(_provider_check_summary(check))
    print(f"written to {args.output}")
    return 0


def _cmd_native_mtp_capability_report(args: argparse.Namespace) -> int:
    try:
        report = capability_report_for_target(Path(args.target_model_path))
    except NativeMTPCollectorError as exc:
        print(f"Failed to determine native-MTP capability: {exc}", file=sys.stderr)
        return 1

    if args.output:
        report.write_json(args.output)
        print(f"Native-MTP capability report written to {args.output}")
    else:
        print(report.to_json())
    return 0 if report.supported else 3


def _native_mtp_collect_argv(args: argparse.Namespace) -> tuple[str, ...]:
    invocation = getattr(args, "_invocation", None)
    if invocation is not None:
        return tuple(invocation)

    reconstructed = [
        "llmtracefx-optimizer",
        "native-mtp",
        "collect",
        "--run-id",
        args.run_id,
        "--target-model-path",
        args.target_model_path,
        "--mtp-sidecar-path",
        args.mtp_sidecar_path,
        "--model-id",
        args.model_id,
        "--prompt-file",
        args.prompt_file,
        "--output-dir",
        args.output_dir,
        "--max-tokens",
        str(args.max_tokens),
        "--seed",
        str(args.seed),
        "--configured-depth",
        str(args.configured_depth),
    ]
    for flag, value in (
        ("--model-revision", args.model_revision),
        ("--tokenizer-revision", args.tokenizer_revision),
        ("--quantization", args.quantization),
        ("--accelerator", args.accelerator),
    ):
        if value is not None:
            reconstructed.extend((flag, value))
    return tuple(reconstructed)


def _cmd_native_mtp_collect(args: argparse.Namespace) -> int:
    try:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        config = NativeMTPCollectionConfig(
            run_id=args.run_id,
            target_model_path=Path(args.target_model_path),
            mtp_sidecar_path=Path(args.mtp_sidecar_path),
            model_id=args.model_id,
            prompt=prompt,
            output_dir=Path(args.output_dir),
            command_argv=_native_mtp_collect_argv(args),
            max_tokens=args.max_tokens,
            seed=args.seed,
            configured_depth=args.configured_depth,
            model_revision=args.model_revision,
            tokenizer_revision=args.tokenizer_revision,
            quantization=args.quantization,
            accelerator=args.accelerator,
        )
        result = collect_native_mtp(config, runtime=None)
    except (OSError, UnicodeError, NativeMTPCollectorError) as exc:
        print(f"Failed to collect native-MTP evidence: {exc}", file=sys.stderr)
        return 1

    record_path = config.output_dir / "record.json"
    print(f"Native-MTP experiment record written to {record_path}")
    if result.record.outcome.success:
        return 0
    error_message = (
        result.record.error.message
        if result.record.error is not None
        else "unknown failure"
    )
    print(
        f"Native-MTP collection did not run (capability unsupported): {error_message}",
        file=sys.stderr,
    )
    print(
        f"See {config.output_dir / 'capability_report.json'} for details",
        file=sys.stderr,
    )
    return 1


def _instruments_target_command(args: argparse.Namespace) -> tuple[str, ...]:
    """Extract the profiled program's argv from a trailing ``-- cmd ...``.

    argparse leaves the separator in place for REMAINDER, so a leading
    ``--`` is stripped. The command is never joined into a string and is
    never passed through a shell.
    """
    command = list(getattr(args, "target_command", []) or [])
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise InstrumentsCommandError(
            "no program to profile. Append the command after '--', for "
            "example: instruments record --output-trace run.trace "
            "--output-dir out -- ./my-inference-script --tokens 128"
        )
    return tuple(command)


def _cmd_instruments_capability(args: argparse.Namespace) -> int:
    try:
        report = detect_xctrace_capability(
            runner=SubprocessCommandRunner(), template=args.template
        )
    except InstrumentsProcessError as exc:
        print(f"Failed to probe xctrace: {exc}", file=sys.stderr)
        return 1

    if args.output:
        report.write_json(args.output)
        print(f"xctrace capability report written to {args.output}")
    else:
        print(report.to_json())
    if not report.supported:
        print(f"xctrace unavailable: {report.reason}", file=sys.stderr)
        if report.remediation:
            print(f"Remediation: {report.remediation}", file=sys.stderr)
    return capability_exit_code(report.capability)


def _cmd_instruments_plan(args: argparse.Namespace) -> int:
    try:
        command = _instruments_target_command(args)
        plan = plan_trace(
            runner=SubprocessCommandRunner(),
            command=command,
            output_trace=Path(args.output_trace),
            output_dir=Path(args.output_dir),
            template=args.template,
            time_limit=args.time_limit,
        )
    except (InstrumentsCommandError, InstrumentsProcessError) as exc:
        print(f"Failed to plan a trace: {exc}", file=sys.stderr)
        return 1

    print(plan.to_json())
    print(
        "\nDry run: nothing was recorded and no file was written.",
        file=sys.stderr,
    )
    if not plan.ready:
        for prerequisite in plan.prerequisites:
            print(f"Unmet prerequisite: {prerequisite}", file=sys.stderr)
        return 3
    return 0


def _cmd_instruments_record(args: argparse.Namespace) -> int:
    try:
        command = _instruments_target_command(args)
        collection = record_trace(
            runner=SubprocessCommandRunner(),
            launcher=SubprocessProcessLauncher(),
            command=command,
            output_trace=Path(args.output_trace),
            output_dir=Path(args.output_dir),
            template=args.template,
            time_limit=args.time_limit,
            table_schema=None if args.no_export else args.table_schema,
        )
    except (
        InstrumentsCommandError,
        InstrumentsExportError,
        InstrumentsProcessError,
        InstrumentsRecordError,
        OSError,
    ) as exc:
        print(f"Failed to record a trace: {exc}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    if collection.wrote_artifacts:
        print(
            "Instruments evidence written to "
            f"{output_dir / 'instruments_evidence.json'}"
        )
    if collection.succeeded:
        if collection.message:
            print(collection.message)
        return 0
    if collection.export_failed:
        # The recording itself completed, so saying it did not would be
        # wrong, but the run produced no measurement and must not exit 0.
        print(f"Recorded, but the export failed: {collection.message}", file=sys.stderr)
        print(
            "The trace bundle is on disk and can be exported later with "
            "`instruments import`.",
            file=sys.stderr,
        )
        return 1
    print(f"Recording did not complete: {collection.message}", file=sys.stderr)
    if collection.wrote_artifacts:
        print(f"Artifacts preserved in {output_dir}", file=sys.stderr)
    else:
        # Saying "evidence written" here would point the reader at a
        # previous run's metrics as though this run had produced them,
        # which is exactly what refusing to write was protecting.
        print(
            "Nothing was written. Any files already in "
            f"{output_dir} belong to an earlier run and were left "
            "untouched.",
            file=sys.stderr,
        )
    return 1


def _cmd_instruments_import(args: argparse.Namespace) -> int:
    try:
        collection = import_trace(
            runner=SubprocessCommandRunner(),
            trace_path=Path(args.trace),
            output_dir=Path(args.output_dir),
            template=args.template,
            table_schema=None if args.no_export else args.table_schema,
        )
    except (
        InstrumentsExportError,
        InstrumentsProcessError,
        OSError,
    ) as exc:
        print(f"Failed to import the trace: {exc}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    print(f"Instruments evidence written to {output_dir / 'instruments_evidence.json'}")
    if collection.message:
        print(collection.message)
    if not collection.capability.supported:
        print(f"xctrace unavailable: {collection.capability.reason}", file=sys.stderr)
        return 3
    return 0


def _cmd_parse_llama_cpp(args: argparse.Namespace) -> int:
    stdout_text = (
        Path(args.stdout_file).read_text(encoding="utf-8") if args.stdout_file else ""
    )
    stderr_text = (
        Path(args.stderr_file).read_text(encoding="utf-8") if args.stderr_file else ""
    )
    if not stdout_text and not stderr_text:
        print("Provide at least one of --stdout-file/--stderr-file", file=sys.stderr)
        return 1

    command_argv = args.llama_command
    if command_argv and command_argv[0] == "--":
        command_argv = command_argv[1:]
    if not command_argv:
        print(
            "Provide the executed command after a literal '--', e.g. "
            "`... --run-id x -- llama-cli -m model.gguf`",
            file=sys.stderr,
        )
        return 1
    command_argv = _redact_credential_flag_values(command_argv)

    try:
        record = build_experiment_record(
            run_id=args.run_id,
            started_at=utc_now_iso(),
            platform=_platform_from_manifest(accelerator=args.accelerator),
            model=ModelInfo(
                model_id=args.model_id,
                model_revision=args.model_revision,
                tokenizer_revision=args.tokenizer_revision,
                quantization=args.quantization,
            ),
            command=CommandInfo(argv=tuple(command_argv)),
            repetition=RepetitionInfo(
                warmup_repetitions=args.warmup_repetitions,
                measured_repetitions=args.measured_repetitions,
                repetition_index=args.repetition_index,
            ),
            stdout_text=stdout_text,
            stderr_text=stderr_text,
            runtime_version=args.runtime_version,
            runtime_git_revision=args.runtime_git_revision,
            speculative_method=args.speculative_method,
        )
    except (LlamaCppParseError, SchemaValidationError) as exc:
        print(f"Failed to parse llama.cpp output: {exc}", file=sys.stderr)
        return 1

    if args.output:
        record.write_json(args.output)
        print(f"Experiment record written to {args.output}")
    else:
        print(record.to_json())
    return 0


def _speculative_server_evidence(
    paths: Sequence[str], records: Sequence[ExperimentRecord]
) -> dict[str, dict[str, Any]] | None:
    """Server metrics evidence that ``collect-api`` wrote next to each record.

    A directory holding more than one speculative record cannot say which
    record its evidence belongs to, so its evidence is not used.
    """
    parents = [Path(path).resolve().parent for path in paths]
    found: dict[str, dict[str, Any]] = {}
    for parent, record in zip(parents, records, strict=True):
        evidence_path = parent / SERVER_METRICS_EVIDENCE_NAME
        if not evidence_path.is_file():
            continue
        if parents.count(parent) > 1:
            print(
                f"Ignoring {evidence_path}: several speculative records share "
                "its directory",
                file=sys.stderr,
            )
            continue
        found[record.run_id] = read_json_artifact(
            evidence_path, expected_kind=EVIDENCE_KIND
        )
    return found or None


def _cmd_doctor_speculative(args: argparse.Namespace) -> int:
    try:
        baseline_records = [ExperimentRecord.read_json(path) for path in args.baseline]
        speculative_records = [
            ExperimentRecord.read_json(path) for path in args.speculative
        ]
    except SchemaValidationError as exc:
        print(f"Invalid ExperimentRecord input: {exc}", file=sys.stderr)
        return 1
    try:
        server_evidence = _speculative_server_evidence(
            args.speculative, speculative_records
        )
    except ExportError as exc:
        print(f"Invalid server metrics evidence: {exc}", file=sys.stderr)
        return 1

    report = diagnose_speculative_regression(
        baseline_records,
        speculative_records,
        min_repetitions=args.min_repetitions,
        relative_threshold=args.relative_threshold,
        server_evidence=server_evidence,
    )
    payload = asdict(report)
    payload["verdict"] = report.verdict.value
    print(json.dumps(payload, indent=2))
    return 0 if report.verdict.value != "inconclusive" else 2


def _optional_workload_pack(args: argparse.Namespace) -> WorkloadPack | None:
    """Load ``--workload-pack`` when given; raises ``WorkloadPackError``."""
    path = getattr(args, "workload_pack", None)
    return None if path is None else load_workload_pack(path)


def _cmd_workloads_list(args: argparse.Namespace) -> int:
    try:
        pack = _optional_workload_pack(args)
    except WorkloadPackError as exc:
        print(f"Invalid workload pack: {exc}", file=sys.stderr)
        return 1
    for workload in WORKLOADS if pack is None else pack.workloads:
        print(f"{workload.workload_id}\t{workload.category.value}\tv{workload.version}")
    return 0


def _cmd_workloads_validate_pack(args: argparse.Namespace) -> int:
    try:
        pack = load_workload_pack(args.pack)
    except WorkloadPackError as exc:
        print(f"Invalid workload pack: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "pack_id": pack.pack_id,
                "pack_version": pack.pack_version,
                "sha256": pack.sha256,
                "workloads": [
                    {
                        "workload_id": workload.workload_id,
                        "category": workload.category.value,
                        "declared_version": declared.version,
                        "version": workload.version,
                    }
                    for declared, workload in zip(
                        pack.declared_workloads, pack.workloads, strict=True
                    )
                ],
            },
            indent=2,
        )
    )
    return 0


def _cmd_workloads_generate_matrix(args: argparse.Namespace) -> int:
    try:
        pack = _optional_workload_pack(args)
    except WorkloadPackError as exc:
        print(f"Invalid workload pack: {exc}", file=sys.stderr)
        return 1
    context_tiers = (
        tuple(ContextTier(value) for value in args.context_tiers)
        if args.context_tiers
        else tuple(ContextTier)
    )
    manifest = generate_matrix(
        model_id=args.model_id,
        model_family=args.model_family,
        output_dir=args.output_dir,
        target_model_path=args.target_model_path,
        mtp_sidecar_path=args.mtp_sidecar_path,
        workload_pack=pack,
        context_tiers=context_tiers,
        max_tokens=args.max_tokens,
    )
    write_matrix(manifest)

    runnable = sum(1 for entry in manifest.entries if entry.runnable)
    print(
        f"Wrote {len(manifest.entries)} planned matrix entries "
        f"({runnable} runnable) to {args.output_dir}/manifest.json. "
        "No model was loaded or downloaded."
    )
    return 0


def _cmd_workloads_evaluate(args: argparse.Namespace) -> int:
    try:
        pack = _optional_workload_pack(args)
    except WorkloadPackError as exc:
        print(f"Invalid workload pack: {exc}", file=sys.stderr)
        return 1
    try:
        workload = resolve_workload(args.workload_id, pack)
    except KeyError:
        print(
            f"Unknown workload: {args.workload_id!r} is not in the "
            f"{workload_source(pack)}",
            file=sys.stderr,
        )
        return 1

    response_text = Path(args.response_file).read_text(encoding="utf-8")
    try:
        outcome = evaluate_workload(workload, response_text)
    except WorkloadSchemaError as exc:
        print(f"Failed to evaluate workload: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "success": outcome.success,
                "quality_score": outcome.quality_score,
                "quality_metric": outcome.quality_metric,
                "notes": outcome.notes,
            },
            indent=2,
        )
    )
    return 0 if outcome.success else 1


def _row_selection_from_args(args: argparse.Namespace) -> RowSelection:
    return RowSelection(
        run_ids=frozenset(args.run_id) if args.run_id else None,
        categories=frozenset(args.category) if args.category else None,
        context_tiers=frozenset(args.context_tier) if args.context_tier else None,
        decode_modes=frozenset(args.mode) if args.mode else None,
    )


def _optional_run_binding(args: argparse.Namespace) -> RunBinding | None:
    """Best-effort binding for dry-run reporting: ``None`` on any problem.

    Invalid/missing paths are surfaced as per-row blockers by
    ``plan_selected_rows`` rather than aborting the dry run outright.
    """
    if not args.model_path:
        return None
    try:
        return RunBinding(
            target_model_path=Path(args.model_path),
            draft_model_path=(
                Path(args.draft_model_path) if args.draft_model_path else None
            ),
            seed=args.seed,
            num_draft_tokens=args.num_draft_tokens,
        )
    except VerifyError:
        return None


def _task_verdict(status: RowStatus, record: ExperimentRecord | None) -> str:
    """`` (task pass: metric=1.00)`` for a graded row, otherwise empty.

    Grader notes stay in final_record.json: they can quote the model's
    answer, which does not belong on stdout.
    """
    if status != RowStatus.COMPLETED or record is None:
        return ""
    outcome = record.outcome
    if outcome.quality_metric is None:
        return ""
    verdict = "pass" if outcome.success else "fail"
    score = "" if outcome.quality_score is None else f"={outcome.quality_score:.2f}"
    return f" (task {verdict}: {outcome.quality_metric}{score})"


def _cmd_workloads_run(args: argparse.Namespace) -> int:
    matrix_path = Path(args.matrix)
    try:
        manifest = MatrixManifest.read_json(matrix_path)
    except (OSError, MatrixSchemaError) as exc:
        print(f"Failed to load matrix manifest: {exc}", file=sys.stderr)
        return 1

    selection = _row_selection_from_args(args)
    output_dir = Path(args.output_dir)
    manifest_dir = matrix_path.parent

    if args.dry_run:
        plans = plan_selected_rows(
            manifest,
            manifest_dir=manifest_dir,
            output_dir=output_dir,
            selection=selection,
            binding=_optional_run_binding(args),
        )
        if not plans:
            print("No matrix rows matched the selection filters", file=sys.stderr)
            return 1
        for plan in plans:
            label = (
                "UNSUPPORTED"
                if plan.unsupported
                else ("READY" if plan.ready else "BLOCKED")
            )
            print(
                f"[{label}] {plan.entry.run_id} "
                f"({plan.entry.decode_mode}, {plan.entry.context_tier})"
            )
            print(f"    prompt file: {plan.prompt_path}")
            print(f"    collection dir: {plan.collection_dir}")
            print(f"    final record: {plan.final_record_path}")
            if plan.unsupported:
                print(f"    unsupported reason: {plan.unsupported_reason}")
            for blocker in plan.blockers:
                print(f"    blocker: {blocker}")

        blocked = sum(1 for plan in plans if not plan.unsupported and not plan.ready)
        unsupported = sum(1 for plan in plans if plan.unsupported)
        print(
            f"{len(plans)} row(s) selected, {blocked} blocked, "
            f"{unsupported} unsupported; no model was loaded or downloaded"
        )
        return 0 if blocked == 0 else 2

    if not args.model_path:
        print("--model-path is required unless --dry-run is set", file=sys.stderr)
        return 1

    try:
        binding = RunBinding(
            target_model_path=Path(args.model_path),
            draft_model_path=(
                Path(args.draft_model_path) if args.draft_model_path else None
            ),
            seed=args.seed,
            num_draft_tokens=args.num_draft_tokens,
        )
    except VerifyError as exc:
        print(f"Invalid model path binding: {exc}", file=sys.stderr)
        return 1

    results = run_selected_rows(
        manifest,
        manifest_dir=manifest_dir,
        output_dir=output_dir,
        selection=selection,
        binding=binding,
        resume=not args.no_resume,
        runtime_factory=MLXLMRuntime,
    )
    if not results:
        print("No matrix rows matched the selection filters", file=sys.stderr)
        return 1

    for result in results:
        status = result.verification.status.value.upper()
        verdict = _task_verdict(result.verification.status, result.final_record)
        suffix = f": {result.verification.reason}" if result.verification.reason else ""
        print(f"[{status}] {result.entry.run_id}{verdict}{suffix}")

    failed = sum(1 for r in results if r.verification.status == RowStatus.FAILED)
    inconclusive = sum(
        1 for r in results if r.verification.status == RowStatus.INCONCLUSIVE
    )
    print(f"Artifacts written to {output_dir}")
    if failed:
        return 1
    if inconclusive:
        return 2
    return 0


def _resolved_api_profile(args: argparse.Namespace) -> APIProfile | None:
    return None if args.profile is None else profile_by_name(args.profile)


def _api_binding_from_args(args: argparse.Namespace) -> APIBinding:
    """Build the provider binding, letting explicit flags beat the profile.

    A profile supplies defaults and nothing more, so every value it
    carries can be overridden. That keeps an unlisted provider a first
    class citizen: omit ``--profile`` and pass the three fields it would
    have filled in.
    """
    profile = _resolved_api_profile(args)
    provider = args.provider or (profile.provider_label if profile else None)
    endpoint = args.endpoint or (profile.endpoint if profile else None)
    api_key_env = args.api_key_env or (profile.credential_env_var if profile else None)

    missing = [
        name
        for name, value in (
            ("--provider", provider),
            ("--endpoint", endpoint),
            ("--api-key-env", api_key_env),
        )
        if not value
    ]
    if missing:
        raise APIVerifyError(
            f"{', '.join(missing)} must be given explicitly when --profile is "
            f"not used; known profiles are {', '.join(PROFILE_NAMES)}"
        )

    system_prompt = (
        Path(args.system_prompt_file).read_text(encoding="utf-8")
        if args.system_prompt_file
        else None
    )
    # ``missing`` is empty here, so these three are strings; asserting it
    # keeps that obvious to a reader and to the type checker.
    assert provider is not None and endpoint is not None and api_key_env is not None
    routing_requested = any(
        (
            args.route_provider,
            args.disable_provider_fallbacks,
            args.require_provider_parameters,
            args.max_provider_prompt_price is not None,
            args.max_provider_completion_price is not None,
        )
    )
    routing = (
        ProviderRouting(
            order=tuple(args.route_provider or ()),
            allow_fallbacks=(False if args.disable_provider_fallbacks else None),
            require_parameters=(True if args.require_provider_parameters else None),
            max_prompt_price_per_million=args.max_provider_prompt_price,
            max_completion_price_per_million=args.max_provider_completion_price,
        )
        if routing_requested
        else None
    )
    binding = APIBinding(
        provider=provider,
        endpoint=endpoint,
        model_id=args.model_id,
        credential_env_var=api_key_env,
        model_revision=args.model_revision,
        system_prompt=system_prompt,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        request_timeout_seconds=args.request_timeout,
        max_stream_events=args.max_stream_events,
        top_logprobs=args.top_logprobs,
        extensions=ProviderExtensions(
            reasoning_effort=args.reasoning_effort,
            thinking_type=args.thinking,
            clear_thinking=(
                None if args.clear_thinking is None else args.clear_thinking == "true"
            ),
            provider_request_id=args.provider_request_id,
            routing=routing,
        ),
    )
    binding.validate()
    return binding


def _cmd_workloads_list_api_profiles(args: argparse.Namespace) -> int:
    print(
        json.dumps(
            {"profiles": [profile.to_dict() for profile in API_PROFILES]}, indent=2
        )
    )
    return 0


def _effective_api_key_env(args: argparse.Namespace) -> str | None:
    """The credential variable this invocation will actually read.

    ``--api-key-env`` may be left unset and supplied by the profile, so
    reading the flag alone misses the name in the common case. Every
    diagnostic in this command scrubs against the resolved name, because
    scrubbing against ``None`` silently scrubs nothing.
    """
    if args.api_key_env:
        return str(args.api_key_env)
    try:
        profile = _resolved_api_profile(args)
    except APIProfileError:
        return None
    return profile.credential_env_var if profile is not None else None


class _EngineProbeUnusable(Exception):
    """The run's first engine capture failed, so no row should send."""


def _cmd_workloads_run_api(args: argparse.Namespace) -> int:
    # Resolved once, up front, so that every failure path below scrubs
    # against the same name the request would have used.
    key_env = _effective_api_key_env(args)

    # Before anything is read, planned, created or printed. A credential
    # pasted into a path is the one leak no downstream redactor can undo,
    # because creating the directory writes it into the filesystem itself,
    # where it outlives the process and lands in backups and shell
    # completion. The collector refuses this too, but only once a row
    # reaches it, which is after the output directory has been created and
    # after an unsupported or early-failing row has already written its
    # verification.json under that name.
    credential = os.environ.get(key_env, "").strip() if key_env else ""
    if credential:
        path_values = [
            ("--output-dir", args.output_dir),
            ("--matrix", args.matrix),
        ]
        for label, value in (
            ("--budget-plan", args.budget_plan),
            ("--budget-ledger", args.budget_ledger),
            ("--engine-config", args.engine_config),
        ):
            if value is not None:
                path_values.append((label, value))
        for label, value in path_values:
            if _contains_credential(str(value), credential):
                # The offending value is named by its flag and never
                # echoed; it is the credential.
                print(
                    f"llmtracefx-optimizer: error: the value named by "
                    f"--api-key-env appears in {label}; refusing to run "
                    "because that value would be written into the "
                    "filesystem as a path, where no redactor can reach it",
                    file=sys.stderr,
                )
                return 1

    matrix_path = Path(args.matrix)
    try:
        manifest = MatrixManifest.read_json(matrix_path)
    except (OSError, UnicodeError, MatrixSchemaError) as exc:
        # ``OSError`` embeds the path it failed on, and that path came from
        # the caller, so it is scrubbed like any other caller-supplied text
        # rather than trusted because a path is not usually a secret.
        print(
            f"Failed to load matrix manifest: {_scrubbed_detail(key_env, exc)}",
            file=sys.stderr,
        )
        return 1

    try:
        binding = _api_binding_from_args(args)
    except (
        OSError,
        UnicodeError,
        APIProfileError,
        APIVerifyError,
        OpenAIStreamCollectorError,
    ) as exc:
        # ``ProviderExtensions`` validates in its own constructor and raises
        # the collector's error type before ``binding.validate()`` gets a
        # chance to translate it, and its message quotes the rejected value.
        # It has to be caught here or it escapes as an unscrubbed traceback.
        print(
            f"Failed to configure API workload execution: "
            f"{_scrubbed_detail(key_env, exc)}",
            file=sys.stderr,
        )
        return 1

    # Checked before the dry run and before any row, so a bad declaration
    # or an endpoint the probe cannot place fails the same way either way.
    probe_credential = os.environ.get(binding.credential_env_var, "").strip() or None
    declared: dict[str, Any] = {}
    try:
        if args.engine_config is not None:
            declared = load_engine_config(
                Path(args.engine_config), credential=probe_credential
            )
        engine_plan = (
            None
            if args.engine_probe is None and args.engine_config is None
            else describe_engine_capture(
                probe=args.engine_probe, endpoint=binding.endpoint, declared=declared
            )
        )
    except EngineConfigError as exc:
        print(
            f"llmtracefx-optimizer: error: {_scrubbed_detail(key_env, exc)}",
            file=sys.stderr,
        )
        return 1

    selection = _row_selection_from_args(args)
    output_dir = Path(args.output_dir)
    manifest_dir = matrix_path.parent

    if args.dry_run:
        plans = plan_selected_api_rows(
            manifest,
            manifest_dir=manifest_dir,
            matrix_path=matrix_path,
            output_dir=output_dir,
            selection=selection,
            binding=binding,
            environ=os.environ,
        )
        if not plans:
            print("No matrix rows matched the selection filters", file=sys.stderr)
            return 1

        document = render_plan_document(
            plans, binding=binding, environ=os.environ, engine=engine_plan
        )
        print(document)
        try:
            atomic_write_text(output_dir / "api_request_plan.json", document + "\n")
        except OSError as exc:
            print(
                f"Failed to write request plan: {_scrubbed_detail(key_env, exc)}",
                file=sys.stderr,
            )
            return 1

        blocked = sum(1 for plan in plans if not plan.unsupported and not plan.ready)
        unsupported = sum(1 for plan in plans if plan.unsupported)
        print(
            f"{len(plans)} row(s) selected, {blocked} blocked, "
            f"{unsupported} unsupported; no network request was performed",
            file=sys.stderr,
        )
        return 0 if blocked == 0 else 2

    budget_values = (
        args.budget_plan,
        args.budget_ledger,
        args.budget_request_id,
    )
    if any(value is not None for value in budget_values) and not all(
        value is not None for value in budget_values
    ):
        print(
            "--budget-plan, --budget-ledger and --budget-request-id must be "
            "provided together",
            file=sys.stderr,
        )
        return 1
    budget_gate = None
    if args.budget_plan is not None:
        selected = select_entries(manifest, selection)
        if len(selected) != 1:
            print(
                "budget-gated execution requires exactly one selected matrix "
                "row per invocation",
                file=sys.stderr,
            )
            return 1
        try:
            # Read once before creating any ledger so malformed, ambiguous or
            # over-cap pricing refuses without writing experiment state.
            BudgetPlan.read(Path(args.budget_plan))
            budget_gate = BudgetGate(Path(args.budget_plan), Path(args.budget_ledger))
        except BudgetError as exc:
            print(
                f"Budget gate configuration failed: "
                f"{_scrubbed_detail(key_env, exc)}",
                file=sys.stderr,
            )
            return 1

    engine_capture = None
    if engine_plan is not None:
        # A probe that cannot work at all should stop the run before any
        # row spends a request, not leave every record unverifiable. Only
        # the first capture can stop it, and it happens only once a row is
        # about to send, so resumed or unsupported rows never probe.
        probe_proven = args.engine_probe is None

        def engine_capture() -> EngineConfigInfo:
            nonlocal probe_proven
            info = capture_engine_config(
                probe=args.engine_probe,
                endpoint=binding.endpoint,
                declared=declared,
                credential=probe_credential,
                timeout_seconds=binding.request_timeout_seconds,
                transport_factory=UrllibStreamingTransport,
            )
            if not probe_proven:
                if info.error is not None:
                    raise _EngineProbeUnusable(info.error)
                probe_proven = True
            return info

    try:
        results = run_selected_api_rows(
            manifest,
            manifest_dir=manifest_dir,
            matrix_path=matrix_path,
            output_dir=output_dir,
            selection=selection,
            binding=binding,
            resume=not args.no_resume,
            transport_factory=UrllibStreamingTransport,
            environ=os.environ,
            budget_gate=budget_gate,
            budget_request_id=args.budget_request_id,
            engine_capture=engine_capture,
        )
    except _EngineProbeUnusable as exc:
        print(
            f"llmtracefx-optimizer: error: --engine-probe {args.engine_probe} "
            f"failed before any request was sent: {_scrub_argv_values(str(exc))}",
            file=sys.stderr,
        )
        return 1
    if not results:
        print("No matrix rows matched the selection filters", file=sys.stderr)
        return 1

    for result in results:
        status = result.verification.status.value.upper()
        verdict = _task_verdict(result.verification.status, result.final_record)
        suffix = f": {result.verification.reason}" if result.verification.reason else ""
        # The verification's run_id, not the row's. A row refused for
        # carrying the credential in its path reports "[REJECTED]"
        # there; printing the row's own value would put the key on
        # stdout, which is the thing the refusal exists to prevent.
        print(f"[{status}] {result.verification.run_id}{verdict}{suffix}")

    failed = sum(1 for r in results if r.verification.status == RowStatus.FAILED)
    inconclusive = sum(
        1 for r in results if r.verification.status == RowStatus.INCONCLUSIVE
    )
    print(f"Artifacts written to {output_dir}")
    if failed:
        return 1
    if inconclusive:
        return 2
    return 0


def _cmd_workloads_abandon_budget_request(args: argparse.Namespace) -> int:
    try:
        gate = BudgetGate(Path(args.budget_plan), Path(args.budget_ledger))
        gate.abandon(args.budget_request_id, reason=args.reason)
        snapshot = gate.snapshot()
    except BudgetError as exc:
        print(f"Budget request was not abandoned: {exc}", file=sys.stderr)
        return 1
    entry = next(
        item
        for item in snapshot["entries"]
        if item["request_id"] == args.budget_request_id
    )
    print(
        f"Abandoned {args.budget_request_id} for {entry['model_id']}; "
        f"{entry['accounted_cost_usd']} USD stays charged and the request_id "
        f"can never be retried. Remaining authorized: "
        f"{snapshot['remaining_authorized_usd']} USD"
    )
    return 0


def _cmd_workloads_summarize(args: argparse.Namespace) -> int:
    results_dir = Path(args.results)
    summary = summarize_results(results_dir)
    if args.output:
        write_summary(summary, Path(args.output))
        print(f"Verification summary written to {args.output}")
    else:
        print(summary.to_json())
    return 0 if summary.overall.total > 0 else 1


def _cmd_tune(args: argparse.Namespace) -> int:
    try:
        policy = TunePolicy.from_file(args.policy)
    except (OSError, UnicodeError, TunePolicyError) as exc:
        print(f"Invalid tune policy: {exc}", file=sys.stderr)
        return 1

    results_dirs = tuple(Path(path) for path in args.results)
    try:
        report = tune(results_dirs=results_dirs, policy=policy)
    except TuneInputError as exc:
        print(f"Invalid tuning input: {exc}", file=sys.stderr)
        return 1

    print(format_report_text(report, verbose=args.explain))

    if args.output:
        atomic_write_text(Path(args.output), report.to_json() + "\n")
        print(f"\nTune report written to {args.output}")

    if not report.groups:
        print(
            "\nNo comparable groups were found across the given results "
            "directories.",
            file=sys.stderr,
        )
        return 1
    return 0 if report.has_recommendation else 2


def _cmd_tune_report(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    try:
        report = TuneReport.read_json(input_path)
    except (OSError, UnicodeError) as exc:
        print(f"Could not read tune report input {input_path}: {exc}", file=sys.stderr)
        return 1
    except TuneReportValidationError as exc:
        print(f"Invalid tune report in {input_path}: {exc}", file=sys.stderr)
        return 1

    html_document = render_tune_report_html(report, redact_paths=not args.include_paths)

    output_path = Path(args.output)
    try:
        atomic_write_text(output_path, html_document)
    except OSError as exc:
        print(
            f"Could not write tune report HTML to {output_path}: {exc}", file=sys.stderr
        )
        return 1

    print(f"Tune report HTML written to {output_path}")
    if args.include_paths:
        print("Full local artifact paths are included (--include-paths was set).")
    else:
        print(
            "Local artifact paths were redacted to basenames/stable labels; "
            "rerun with --include-paths to include full paths."
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        policy = ComparePolicy.from_file(args.policy)
    except (OSError, UnicodeError, ComparePolicyError) as exc:
        print(f"Invalid compare policy: {exc}", file=sys.stderr)
        return 1

    pricing: PricingManifest | None = None
    pricing_path: str | None = None
    if args.pricing:
        try:
            pricing = PricingManifest.from_file(args.pricing)
        except (OSError, UnicodeError, PricingError) as exc:
            print(f"Invalid pricing manifest: {exc}", file=sys.stderr)
            return 1
        pricing_path = str(args.pricing)

    # A tune report is published under "Corroborating tune reports" in the
    # provenance section, so an unreadable or malformed one would assert
    # corroboration that does not exist. It is validated for the same reason
    # the pricing manifest is hashed: provenance has to be true. Nothing from
    # it is merged into the comparison.
    for raw_tune_report in args.tune_report or ():
        tune_report_path = Path(raw_tune_report)
        try:
            TuneReport.read_json(tune_report_path)
        except (OSError, UnicodeError) as exc:
            print(
                f"Could not read tune report {tune_report_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        except TuneReportValidationError as exc:
            print(
                f"Invalid tune report in {tune_report_path}: {exc}",
                file=sys.stderr,
            )
            return 1

    try:
        report = compare(
            results_dirs=tuple(Path(path) for path in args.results),
            policy=policy,
            pricing=pricing,
            pricing_manifest_path=pricing_path,
            tune_report_paths=tuple(args.tune_report or ()),
        )
    except CompareEvidenceError as exc:
        print(f"Invalid comparison input: {exc}", file=sys.stderr)
        return 1

    print(format_compare_report_text(report, verbose=args.explain))

    if args.output:
        output_path = Path(args.output)
        try:
            atomic_write_text(output_path, report.to_json() + "\n")
        except OSError as exc:
            # The comparison already succeeded; losing all of it behind a
            # stack trace because the destination is unwritable is the one
            # failure here that costs the user real work.
            print(
                f"Could not write compare report JSON to {output_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        print(f"\nCompare report written to {args.output}")

    if not report.strata:
        print(
            "\nNo comparable units were found across the given results " "directories.",
            file=sys.stderr,
        )
        return 1
    return 0 if report.has_recommendation else 2


def _cmd_compare_ab(args: argparse.Namespace) -> int:
    if args.min_speedup is not None and not args.speculative:
        print(
            "Invalid compare-ab input: --min-speedup only applies with --speculative",
            file=sys.stderr,
        )
        return 1
    try:
        report = compare_ab(
            a_dirs=tuple(Path(path) for path in args.a),
            b_dirs=tuple(Path(path) for path in args.b),
            vary=tuple(args.vary or ()),
            accept_difference=tuple(args.accept_difference or ()),
            alpha=args.alpha,
            speculative=args.speculative,
            min_speedup=(
                DEFAULT_MIN_SPEEDUP if args.min_speedup is None else args.min_speedup
            ),
            kv_cache=args.kv_cache,
        )
    except AbInputError as exc:
        print(f"Invalid compare-ab input: {exc}", file=sys.stderr)
        return 1

    print(format_ab_text(report, explain=args.explain))

    if args.output:
        output_path = Path(args.output)
        try:
            atomic_write_text(output_path, report.to_json() + "\n")
        except OSError as exc:
            print(
                f"Could not write compare-ab report JSON to {output_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        print(f"\nCompare-ab report written to {args.output}")
    return 0 if report.clean else 2


def _cmd_compare_report(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    try:
        report = CompareReport.read_json(input_path)
    except (OSError, UnicodeError) as exc:
        print(
            f"Could not read compare report input {input_path}: {exc}",
            file=sys.stderr,
        )
        return 1
    except CompareReportValidationError as exc:
        print(f"Invalid compare report in {input_path}: {exc}", file=sys.stderr)
        return 1

    html_document = render_compare_report_html(
        report, redact_paths=not args.include_paths
    )
    output_path = Path(args.output)
    try:
        atomic_write_text(output_path, html_document)
    except OSError as exc:
        print(
            f"Could not write compare report HTML to {output_path}: {exc}",
            file=sys.stderr,
        )
        return 1

    print(f"Compare report HTML written to {output_path}")
    if args.include_paths:
        print("Full local artifact paths are included (--include-paths was set).")
    else:
        print(
            "Local artifact paths were redacted to basenames/stable labels; "
            "rerun with --include-paths to include full paths."
        )
    if report.pricing is not None and report.pricing.rates_are_illustrative:
        print(
            "The pricing manifest declares illustrative rates, so every "
            "monetary figure in the report is an example, not a price."
        )
    return 0


def _exit_code_severity(code: int) -> int:
    """Rank exit codes so a hard failure always outranks an inconclusive one.

    Mirrors the precedence already implied by every other subcommand in
    this CLI: ``1`` (invalid input / hard failure) is worse than ``2``
    (evidence collected but inconclusive), which is worse than ``0``.
    """
    if code == 1:
        return 2
    if code == 2:
        return 1
    return 0


def _combine_exit_codes(*codes: int) -> int:
    return max(codes, key=_exit_code_severity)


def _resolve_optimize_paths(args: argparse.Namespace) -> dict[str, Path | None]:
    output_dir = Path(args.results).expanduser().resolve(strict=False)
    return {
        "matrix": Path(args.matrix).expanduser().resolve(strict=False),
        "policy": Path(args.policy).expanduser().resolve(strict=False),
        "report-json": (
            Path(args.report_json).expanduser().resolve(strict=False)
            if args.report_json
            else None
        ),
        "report-html": (
            Path(args.report_html).expanduser().resolve(strict=False)
            if args.report_html
            else None
        ),
        "summary-json": (
            Path(args.summary_json).expanduser().resolve(strict=False)
            if args.summary_json
            else output_dir / "optimize_summary.json"
        ),
        "results": output_dir,
    }


def _filesystem_is_case_insensitive(path: Path) -> bool:
    """Detect case folding read-only using the nearest existing ancestor."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    while probe != probe.parent:
        name = probe.name
        for index, character in enumerate(name):
            if not character.isalpha():
                continue
            swapped = character.swapcase()
            if swapped == character:
                continue
            alias = probe.with_name(name[:index] + swapped + name[index + 1 :])
            try:
                return alias.exists() and alias.samefile(probe)
            except OSError:
                return False
        probe = probe.parent
    return False


def _paths_alias(left: Path, right: Path) -> bool:
    left = left.expanduser().resolve(strict=False)
    right = right.expanduser().resolve(strict=False)
    if left == right:
        return True
    if left.exists() and right.exists():
        try:
            if left.samefile(right):
                return True
        except OSError:
            # A path that cannot be stat'ed here is not proof of distinctness;
            # fall through to the case-insensitive comparison below.
            pass
    return str(left).casefold() == str(
        right
    ).casefold() and _filesystem_is_case_insensitive(left)


def _validate_optimize_paths(paths: dict[str, Path | None]) -> str | None:
    """Reject aliases that could overwrite optimize inputs or artifacts."""
    configured: list[tuple[str, Path]] = []
    for label in ("matrix", "policy", "report-json", "report-html", "summary-json"):
        path = paths[label]
        if path is not None:
            configured.append((label, path))
    for (left_label, left), (right_label, right) in combinations(configured, 2):
        if _paths_alias(left, right):
            return (
                "optimize paths must be distinct; "
                f"{left_label} and {right_label} alias {left}"
            )
    return None


def _validate_optimize_plan_paths(
    paths: dict[str, Path | None], plans: tuple[RowPlan, ...]
) -> str | None:
    """Prevent optimize inputs/outputs from aliasing selected-row artifacts."""
    configured = [
        (label, path)
        for label in (
            "matrix",
            "policy",
            "report-json",
            "report-html",
            "summary-json",
        )
        if (path := paths[label]) is not None
    ]
    for plan in plans:
        artifacts = (
            ("prompt", plan.prompt_path),
            ("verification", plan.verification_path),
            ("final record", plan.final_record_path),
            ("collector record", plan.collection_dir / "record.json"),
            ("response", plan.collection_dir / "response.txt"),
            ("environment", plan.collection_dir / "environment.json"),
        )
        for label, path in configured:
            for artifact_label, artifact_path in artifacts:
                if _paths_alias(path, artifact_path):
                    return (
                        f"optimize {label} path aliases selected run "
                        f"{plan.entry.run_id!r} {artifact_label} artifact: {path}"
                    )
    return None


def _cmd_optimize(args: argparse.Namespace) -> int:
    """Compose row execution, offline tuning, and report rendering.

    Reuses ``workloads.verify.run_selected_rows``/``plan_selected_rows``,
    ``tune.tuner.tune``, and ``tune.report_html.render_tune_report_html``
    exactly as the standalone ``workloads run``/``tune``/``tune-report``
    subcommands do; nothing here duplicates their collection, evaluation,
    tuning, or rendering logic.
    """
    paths = _resolve_optimize_paths(args)
    path_error = _validate_optimize_paths(paths)
    if path_error is not None:
        print(path_error, file=sys.stderr)
        return 1

    matrix_path = paths["matrix"]
    policy_path = paths["policy"]
    output_dir = paths["results"]
    report_json_path = paths["report-json"]
    report_html_path = paths["report-html"]
    summary_path = paths["summary-json"]
    assert matrix_path is not None
    assert policy_path is not None
    assert output_dir is not None
    assert summary_path is not None
    try:
        manifest = MatrixManifest.read_json(matrix_path)
    except (OSError, MatrixSchemaError) as exc:
        print(f"Failed to load matrix manifest: {exc}", file=sys.stderr)
        return 1

    try:
        policy = TunePolicy.from_file(policy_path)
    except (OSError, UnicodeError, TunePolicyError) as exc:
        print(f"Invalid tune policy: {exc}", file=sys.stderr)
        return 1

    selection = _row_selection_from_args(args)
    manifest_dir = matrix_path.parent

    if args.dry_run:
        plans = plan_selected_rows(
            manifest,
            manifest_dir=manifest_dir,
            output_dir=output_dir,
            selection=selection,
            binding=_optional_run_binding(args),
        )
        if not plans:
            print("No matrix rows matched the selection filters", file=sys.stderr)
            return 1
        plan_path_error = _validate_optimize_plan_paths(paths, plans)
        if plan_path_error is not None:
            print(plan_path_error, file=sys.stderr)
            return 1

        for plan in plans:
            label = (
                "UNSUPPORTED"
                if plan.unsupported
                else ("READY" if plan.ready else "BLOCKED")
            )
            print(
                f"[{label}] {plan.entry.run_id} "
                f"({plan.entry.decode_mode}, {plan.entry.context_tier})"
            )
            print(f"    prompt file: {plan.prompt_path}")
            print(f"    collection dir: {plan.collection_dir}")
            print(f"    final record: {plan.final_record_path}")
            if plan.unsupported:
                print(f"    unsupported reason: {plan.unsupported_reason}")
            for blocker in plan.blockers:
                print(f"    blocker: {blocker}")

        blocked = sum(1 for plan in plans if not plan.unsupported and not plan.ready)
        unsupported = sum(1 for plan in plans if plan.unsupported)
        print(
            f"{len(plans)} row(s) selected, {blocked} blocked, "
            f"{unsupported} unsupported"
        )
        print(
            f"Planned tune policy objective: {policy.objective.value} ({policy_path})"
        )
        if report_json_path is not None:
            print(f"Planned tune report JSON: {report_json_path}")
        if report_html_path is not None:
            print(f"Planned tune report HTML: {report_html_path}")
        exit_code = 0 if blocked == 0 else 2
        overall_status = (
            OverallStatus.SUCCESS if exit_code == 0 else OverallStatus.INCONCLUSIVE
        )
        planned_detail = (
            f"{len(plans)} row(s) selected, {blocked} blocked, "
            f"{unsupported} unsupported"
        )
        summary = OptimizeSummary(
            schema_version=OPTIMIZE_SUMMARY_SCHEMA_VERSION,
            generated_at=utc_now_iso(),
            dry_run=True,
            matrix_path=str(matrix_path),
            results_dir=str(output_dir),
            extra_results_dirs=tuple(args.extra_results or ()),
            policy_path=str(policy_path),
            report_json_path=(
                str(report_json_path) if report_json_path is not None else None
            ),
            report_html_path=(
                str(report_html_path) if report_html_path is not None else None
            ),
            phases=(
                PhaseReport(
                    name=PhaseName.PLANNED,
                    status=PhaseStatus.OK,
                    detail=planned_detail,
                ),
                PhaseReport(name=PhaseName.EXECUTED, status=PhaseStatus.NOT_RUN),
                PhaseReport(name=PhaseName.VERIFIED, status=PhaseStatus.NOT_RUN),
                PhaseReport(name=PhaseName.TUNED, status=PhaseStatus.NOT_RUN),
                PhaseReport(name=PhaseName.RENDERED, status=PhaseStatus.NOT_RUN),
            ),
            row_counts=RowStatusCounts(
                total=len(plans),
                ready=sum(1 for plan in plans if plan.ready and not plan.unsupported),
                blocked=blocked,
                unsupported=unsupported,
            ),
            recommendations=(),
            overall_status=overall_status,
            exit_code=exit_code,
        )
        try:
            atomic_write_text(summary_path, summary.to_json() + "\n")
            OptimizeSummary.read_json(summary_path)
        except (OSError, OptimizeSummaryValidationError) as exc:
            print(
                f"Failed to write/validate orchestration summary: {exc}",
                file=sys.stderr,
            )
            return 1
        print(
            "No model was loaded or downloaded, no results were tuned, and "
            "no tune report was written (--dry-run)"
        )
        print(f"Dry-run orchestration summary written to {summary_path}")
        return exit_code

    if report_json_path is None:
        print("--report-json is required unless --dry-run is set", file=sys.stderr)
        return 1
    if not args.model_path:
        print("--model-path is required unless --dry-run is set", file=sys.stderr)
        return 1

    try:
        binding = RunBinding(
            target_model_path=Path(args.model_path),
            draft_model_path=(
                Path(args.draft_model_path) if args.draft_model_path else None
            ),
            seed=args.seed,
            num_draft_tokens=args.num_draft_tokens,
        )
    except VerifyError as exc:
        print(f"Invalid model path binding: {exc}", file=sys.stderr)
        return 1

    plans = plan_selected_rows(
        manifest,
        manifest_dir=manifest_dir,
        output_dir=output_dir,
        selection=selection,
        binding=binding,
    )
    if not plans:
        print("No matrix rows matched the selection filters", file=sys.stderr)
        return 1
    plan_path_error = _validate_optimize_plan_paths(paths, plans)
    if plan_path_error is not None:
        print(plan_path_error, file=sys.stderr)
        return 1

    results = run_selected_rows(
        manifest,
        manifest_dir=manifest_dir,
        output_dir=output_dir,
        selection=selection,
        binding=binding,
        resume=not args.no_resume,
        runtime_factory=MLXLMRuntime,
    )
    if not results:
        print("No matrix rows matched the selection filters", file=sys.stderr)
        return 1

    for result in results:
        status = result.verification.status.value.upper()
        verdict = _task_verdict(result.verification.status, result.final_record)
        suffix = f": {result.verification.reason}" if result.verification.reason else ""
        print(f"[{status}] {result.entry.run_id}{verdict}{suffix}")
    print(f"Artifacts written to {output_dir}")

    counts = RowStatusCounts(
        total=len(results),
        ready=sum(
            1
            for result in results
            if result.verification.status != RowStatus.UNSUPPORTED
        ),
        completed=sum(
            1 for r in results if r.verification.status == RowStatus.COMPLETED
        ),
        skipped=sum(1 for r in results if r.verification.status == RowStatus.SKIPPED),
        failed=sum(1 for r in results if r.verification.status == RowStatus.FAILED),
        unsupported=sum(
            1 for r in results if r.verification.status == RowStatus.UNSUPPORTED
        ),
        inconclusive=sum(
            1 for r in results if r.verification.status == RowStatus.INCONCLUSIVE
        ),
    )

    if counts.failed:
        executed_status = PhaseStatus.FAILED
    elif counts.inconclusive:
        executed_status = PhaseStatus.INCONCLUSIVE
    else:
        executed_status = PhaseStatus.OK

    trustable = counts.completed + counts.skipped
    if counts.failed:
        verified_status = PhaseStatus.FAILED
    elif counts.inconclusive:
        verified_status = PhaseStatus.INCONCLUSIVE
    elif trustable == 0:
        verified_status = PhaseStatus.UNSUPPORTED
    else:
        verified_status = PhaseStatus.OK

    extra_results = tuple(Path(path) for path in (args.extra_results or ()))
    results_dirs = (output_dir, *extra_results)

    tune_report: TuneReport | None = None
    tune_detail: str | None = None
    try:
        tune_report = tune(
            results_dirs=results_dirs,
            policy=policy,
            primary_run_ids=frozenset(result.entry.run_id for result in results),
        )
    except TuneInputError as exc:
        tune_detail = str(exc)
        print(f"Invalid tuning input: {tune_detail}", file=sys.stderr)

    if tune_report is not None:
        print(format_report_text(tune_report, verbose=args.explain))
        if not tune_report.groups:
            tuned_status = PhaseStatus.FAILED
            tune_detail = (
                "no comparable groups were found across the given results "
                "directories"
            )
            print(f"\n{tune_detail}", file=sys.stderr)
        elif not tune_report.has_recommendation:
            tuned_status = PhaseStatus.INCONCLUSIVE
        else:
            tuned_status = PhaseStatus.OK
    else:
        tuned_status = PhaseStatus.FAILED

    recommendations: list[RecommendedCandidate] = []
    if tune_report is not None:
        for group in tune_report.groups:
            if (
                group.outcome == GroupOutcome.RECOMMENDED
                and group.recommended is not None
            ):
                recommendations.append(
                    RecommendedCandidate(
                        group_label=group.group_key.label(),
                        run_ids=group.recommended.run_ids,
                        objective_name=group.recommended.objective_name,
                        objective_value=group.recommended.objective_value,
                    )
                )

    rendered_status = PhaseStatus.SKIPPED
    rendered_detail: str | None = None
    if tune_report is not None:
        try:
            atomic_write_text(report_json_path, tune_report.to_json() + "\n")
            TuneReport.read_json(report_json_path)
        except (OSError, TuneReportValidationError) as exc:
            rendered_status = PhaseStatus.FAILED
            rendered_detail = f"failed to write/validate tune report JSON: {exc}"
            print(rendered_detail, file=sys.stderr)
        else:
            print(f"Tune report JSON written to {report_json_path}")
            rendered_status = PhaseStatus.OK

        if rendered_status == PhaseStatus.OK and report_html_path is not None:
            try:
                html_document = render_tune_report_html(
                    tune_report, redact_paths=not args.include_paths
                )
                atomic_write_text(report_html_path, html_document)
            except OSError as exc:
                rendered_status = PhaseStatus.FAILED
                rendered_detail = f"failed to write tune report HTML: {exc}"
                print(rendered_detail, file=sys.stderr)
            else:
                print(f"Tune report HTML written to {report_html_path}")
    else:
        rendered_detail = "tuning failed; nothing to render"

    exec_code = 1 if counts.failed else (2 if counts.inconclusive else 0)
    tune_code = (
        1
        if tuned_status == PhaseStatus.FAILED
        else 2 if tuned_status == PhaseStatus.INCONCLUSIVE else 0
    )
    rendered_code = 1 if rendered_status == PhaseStatus.FAILED else 0
    exit_code = _combine_exit_codes(exec_code, tune_code, rendered_code)

    if exit_code == 0:
        overall_status = OverallStatus.SUCCESS
    elif exit_code == 2:
        overall_status = OverallStatus.INCONCLUSIVE
    else:
        overall_status = OverallStatus.FAILED

    summary = OptimizeSummary(
        schema_version=OPTIMIZE_SUMMARY_SCHEMA_VERSION,
        generated_at=utc_now_iso(),
        dry_run=False,
        matrix_path=str(matrix_path),
        results_dir=str(output_dir),
        extra_results_dirs=tuple(str(path) for path in extra_results),
        policy_path=str(policy_path),
        report_json_path=str(report_json_path),
        report_html_path=str(report_html_path) if report_html_path else None,
        phases=(
            PhaseReport(name=PhaseName.PLANNED, status=PhaseStatus.OK),
            PhaseReport(name=PhaseName.EXECUTED, status=executed_status),
            PhaseReport(name=PhaseName.VERIFIED, status=verified_status),
            PhaseReport(name=PhaseName.TUNED, status=tuned_status, detail=tune_detail),
            PhaseReport(
                name=PhaseName.RENDERED,
                status=rendered_status,
                detail=rendered_detail,
            ),
        ),
        row_counts=counts,
        recommendations=tuple(recommendations),
        overall_status=overall_status,
        exit_code=exit_code,
    )

    try:
        atomic_write_text(summary_path, summary.to_json() + "\n")
        OptimizeSummary.read_json(summary_path)
    except (OSError, OptimizeSummaryValidationError) as exc:
        print(f"Failed to write/validate orchestration summary: {exc}", file=sys.stderr)
        # The summary itself is the source of truth for what happened; if it
        # cannot be trusted on disk, the whole invocation must be reported
        # as a hard failure regardless of how the individual phases went.
        return 1

    print(f"Orchestration summary written to {summary_path}")
    return exit_code


_MIN_SCRUBBED_ARGUMENT_CHARS = 4

#: Credential-shaped option stems, mapped to this program's own canonical
#: spelling of each one.
#:
#: A mapping rather than a set because the refusal message names the flag,
#: and naming it from the caller's own token means echoing a command-line
#: argument that -- by the very definition of this check -- may be the
#: credential. Splitting the token on ``=`` and printing the left half was
#: believed to be safe, but that safety rested on reasoning about every
#: shape an argument can take rather than on construction, and it left a
#: tainted value flowing into a write to stderr.
#:
#: Resolving the stem to a value defined here instead means nothing derived
#: from the command line reaches an output stream at all. The caller still
#: gets an actionable flag name, just spelled the way this program spells
#: it: someone who typed ``--API_KEY=...`` is told about ``--api-key``.
_CREDENTIAL_ARGUMENT_STEMS: dict[str, str] = {
    "apikey": "--api-key",
    "apikeys": "--api-keys",
    "apisecret": "--api-secret",
    "apitoken": "--api-token",
    "accesskey": "--access-key",
    "accesstoken": "--access-token",
    "auth": "--auth",
    "authorization": "--authorization",
    "authtoken": "--auth-token",
    "bearer": "--bearer",
    "bearertoken": "--bearer-token",
    "clientsecret": "--client-secret",
    "credential": "--credential",
    "credentials": "--credentials",
    "key": "--key",
    "password": "--password",
    "passwd": "--passwd",
    "pwd": "--pwd",
    "secret": "--secret",
    "secretkey": "--secret-key",
    "token": "--token",
}

_GLUED_CREDENTIAL_FLAGS = tuple(
    sorted(
        {
            "--access-key",
            "--access-token",
            "--access_key",
            "--access_token",
            "--api-key",
            "--api-secret",
            "--api-token",
            "--api_key",
            "--api_secret",
            "--api_token",
            "--apikey",
            "--auth",
            "--auth-token",
            "--auth_token",
            "--authorization",
            "--bearer",
            "--bearer-token",
            "--bearer_token",
            "--client-secret",
            "--client_secret",
            "--credential",
            "--key",
            "--passwd",
            "--password",
            "--pwd",
            "--secret",
            "--secret-key",
            "--secret_key",
            "--token",
            "-key",
            "-k",
            "-p",
        }
        | {f"--{stem}" for stem in _CREDENTIAL_ARGUMENT_STEMS},
        key=len,
        reverse=True,
    )
)

#: Scrub state for one parse, held per context rather than in module
#: globals. ``main`` used to set globals and never restore them, so a
#: later ``build_parser().parse_args(...)`` in the same process inherited
#: a populated state that did not describe its own argv and echoed the
#: value it was given. A ``ContextVar`` is restored by its token on every
#: exit path and is not shared between threads.
_scrub_state: ContextVar[tuple[tuple[str, ...], tuple[str, ...]] | None] = ContextVar(
    "llmtracefx_argv_scrub_state", default=None
)


def _option_stem(token: str) -> str:
    """Normalize ``--Api_Key=value`` to ``apikey`` for comparison.

    Spelling is not evidence of intent. A caller reaching for a credential
    flag may type it with dashes, underscores or neither, so the stem is
    compared with all of that removed and the value dropped.
    """
    name = token.split("=", 1)[0].lstrip("-")
    return "".join(character for character in name.lower() if character.isalnum())


def _redact_credential_flag_values(argv: Sequence[str]) -> tuple[str, ...]:
    """Replace the value of any credential-shaped flag in a recorded command.

    ``parse-llama-cpp`` records the command the operator actually ran, and
    ``llama-server`` has its own ``--api-key``. The flag itself is evidence
    worth keeping, the value is a credential that would otherwise be
    written verbatim into ``record.command.argv``. Both the separate and
    the attached form are covered.
    """
    redacted: list[str] = []
    skip_next = False
    for index, token in enumerate(argv):
        if skip_next:
            skip_next = False
            redacted.append("[REDACTED]")
            continue
        if not _is_credential_flag(token):
            glued = _glued_credential_prefix(token)
            redacted.append(f"{glued}[REDACTED]" if glued else token)
            continue
        name, separator, _ = token.partition("=")
        if separator:
            redacted.append(f"{name}=[REDACTED]")
            continue
        following = argv[index + 1] if index + 1 < len(argv) else None
        # A credential flag always takes a value, so whatever follows is
        # redacted whatever it looks like: the base64url alphabet includes
        # ``-``, so skipping values that start like a flag would leak
        # roughly one credential in sixty four. The one token that is not a
        # value is another credential flag, which has its own value after
        # it. Consuming that would leave the real credential untouched, so
        # it is left for the next iteration to handle.
        skip_next = following is not None and not _is_credential_flag(following)
        redacted.append(token)
    return tuple(redacted)


def _glued_credential_prefix(token: str) -> str:
    """The credential flag ``token`` begins with, when it swallowed a value.

    Dropping the space is an ordinary typing slip and an ordinary shell
    habit, so ``--api-keySECRET`` reaches a recorded command as one token.
    Nothing later in the pipeline splits it, so without this the value is
    written into ``record.command.argv`` in full.

    Prefixes are explicit rather than inferred from every credential-like
    word. That keeps legitimate options such as ``--authentication-method``,
    ``--authorization-policy`` and ``--tokenizer-model`` reproducible.
    Because a delimiter is missing, the tail must also have credential
    evidence: a case boundary, a digit, a credential prefix, or a
    non-option alphabet character. Leading ``-`` and ``_`` are retained as
    evidence because both belong to common credential alphabets.
    """
    option_name = token.split("=", 1)[0]
    folded_name = option_name.casefold()
    for prefix in _GLUED_CREDENTIAL_FLAGS:
        if not folded_name.startswith(prefix.casefold()) or len(option_name) == len(
            prefix
        ):
            continue
        tail = option_name[len(prefix) :]
        if prefix in {"--apikeys", "--credentials"} and not tail.startswith(("-", "_")):
            continue
        body = tail.lstrip("-_")
        lowered = body.lower()
        if len(body) < 6:
            return ""
        if not tail.startswith(("-", "_")) and not folded_name.startswith(
            ("--authentication", "--tokenizer")
        ):
            return option_name[: len(prefix)]
        if (
            any(character.isupper() or character.isdigit() for character in body)
            or any(character in "+/=" for character in body)
            or lowered.startswith(
                ("sk-", "sk_", "ghp_", "github_pat_", "xoxb-", "xoxp-", "eyj")
            )
        ):
            return option_name[: len(prefix)]
        # Prefixes are ordered longest first. Once the longest recognized
        # option prefix has been classified as a legitimate option name,
        # shorter aliases such as ``--auth`` must not reinterpret it.
        return ""
    return ""


def _is_credential_flag(token: str) -> bool:
    return token.startswith("-") and _option_stem(token) in _CREDENTIAL_ARGUMENT_STEMS


def _argument_values(
    raw_argv: Sequence[str], literals: Sequence[str] = ()
) -> tuple[str, ...]:
    """Every caller-supplied value in ``raw_argv``, longest first.

    Token syntax is not evidence of what a token is. The property that
    matters is whether this program defined the string, and ``literals``
    answers that, so only a name this program chose is kept out of the
    scrub set. Everything else is a value that argparse would otherwise
    quote back into stderr. Longest first so a value that contains
    another is replaced whole.

    A short cluster such as ``-p<secret>`` is the attached form, so only
    the flag letter is a name and the rest is a value. That is the shape
    ``mysql -p<password>`` teaches, and it is contributed regardless of
    any ``=`` inside it, because a base64 credential ends in ``=`` and
    splitting on it first would leave nothing to redact. A long option
    with a dropped space, ``--api-key<secret>``, is not a name either;
    when a defined option is a prefix of it the tail alone is the value,
    which keeps the diagnostic actionable, and otherwise the whole token
    is treated as a value.
    """
    values: set[str] = set()

    def contribute(candidate: str) -> None:
        # Every non-empty value is collected. How much of it can be
        # replaced safely is decided per rendering in
        # ``_value_renderings``, which drops the bare form for values too
        # short to replace without mangling the surrounding message.
        if candidate:
            values.add(candidate)

    known = frozenset(literals)
    for token in raw_argv:
        if not token.startswith("-"):
            contribute(token)
            continue
        name, separator, attached = token.partition("=")
        if separator:
            contribute(attached)
        if not token.startswith("--"):
            contribute(token[2:])
            continue
        if token in known or name in known:
            continue
        prefix = next(
            (
                literal
                for literal in literals
                if len(literal) < len(token) and token.startswith(literal)
            ),
            "",
        )
        contribute(token[len(prefix) :] if prefix else token)
    return tuple(sorted(values, key=len, reverse=True))


def _value_renderings(value: str) -> tuple[str, ...]:
    """Every spelling of ``value`` an argparse message may contain.

    argparse formats the offending token with ``%r`` in several of its
    messages, not ``%s``: ``invalid choice``, ``ignored explicit
    argument`` and every ``type=`` conversion failure among them.
    ``repr`` escapes each character for which ``str.isprintable()`` is
    false, so a value carrying a trailing newline, a zero-width space, a
    non-breaking space or a backslash never appears in the message in the
    form the caller typed. Replacing only the raw form would then match
    nothing and print the value in full. The escaped body is returned
    alongside the raw form so both spellings are covered; the surrounding
    quotes are left in place because they belong to the message.
    """
    quoted = repr(value)
    if len(value) < _MIN_SCRUBBED_ARGUMENT_CHARS:
        # Too short to replace as a bare substring: a two character value
        # occurs inside ordinary words, and blanking every occurrence
        # would destroy the message that makes the error actionable.
        # argparse always quotes the offending token in the messages that
        # repeat one, so the quoted spellings are both distinctive enough
        # to replace safely and sufficient to keep the guarantee.
        return (quoted, f'"{value}"')
    return (value, quoted[1:-1])


def _scrub_short_bare_tokens(message: str, values: Sequence[str]) -> str:
    """Replace short values only when they occupy a whole diagnostic token."""
    scrubbed = message
    for value in values:
        if not value or len(value) >= _MIN_SCRUBBED_ARGUMENT_CHARS:
            continue
        scrubbed = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(value)}(?![A-Za-z0-9_])",
            "[REDACTED]",
            scrubbed,
        )
    return scrubbed


def _scrub_argv_values(message: str) -> str:
    """Replace every caller-supplied value in ``message``.

    This program's own vocabulary is put beyond reach first, because a
    caller value can be a prefix of one: mistyping ``collect-ap`` would
    otherwise rewrite the valid ``collect-api`` in the list of choices and
    leave the caller without a correct spelling to copy. A literal is only
    protected when no value contains it, so a secret that happens to
    embed an option name is still replaced whole.
    """
    values, literals = _scrub_state.get() or ((), ())
    if not values:
        return message
    renderings = sorted(
        {rendering for value in values for rendering in _value_renderings(value)},
        key=len,
        reverse=True,
    )
    protected = {
        f"\x00PROTECTED{index}VALUE\x00": literal
        for index, literal in enumerate(literals)
        if not any(literal in rendering for rendering in renderings)
    }
    scrubbed = message
    for placeholder, literal in protected.items():
        scrubbed = scrubbed.replace(literal, placeholder)
    for rendering in renderings:
        scrubbed = scrubbed.replace(rendering, "[REDACTED]")
    scrubbed = _scrub_short_bare_tokens(scrubbed, values)
    for placeholder, literal in protected.items():
        scrubbed = scrubbed.replace(placeholder, literal)
    return scrubbed


def _materialize_argv(args: Iterable[str] | None) -> list[str] | None:
    """Read an argument iterable once, so two consumers both see it.

    ``ArgumentParser.parse_args`` accepts any iterable of strings, and the
    scrub scope has to read the tokens to know which values to blank. A
    one-shot iterator would be drained by whichever ran first, leaving the
    other with an empty command line: either the parse silently sees no
    arguments, or the scrub has nothing to blank and the diagnostics echo
    the values verbatim.
    """
    return None if args is None else list(args)


@contextmanager
def _argument_scrub_scope(
    parser: argparse.ArgumentParser, argv: Sequence[str] | None
) -> Iterator[None]:
    """Install the scrub state for the duration of one parse.

    ``main`` is not the only way in: ``build_parser().parse_args(...)`` is
    public, is what a test or an embedding caller reaches for, and used to
    run with the scrub state still at its module defaults. An empty state
    makes ``_scrub_argv_values`` a no-op, so argparse echoed invalid
    choices and unrecognized arguments verbatim.

    An enclosing scope wins. Subparsers are instances of this class too and
    parse a suffix of the command line, so letting the inner parse reinstall
    the state would narrow it to the tokens that subparser happens to see.
    Nesting is detected from the context variable actually being set, not
    from it merely being non-empty, so a scope that has genuinely exited
    can never be mistaken for one still in force.
    """
    if _scrub_state.get() is not None:
        yield
        return
    literals = _parser_literals(parser)
    token = _scrub_state.set(
        (
            _argument_values(list(sys.argv[1:] if argv is None else argv), literals),
            literals,
        )
    )
    try:
        yield
    finally:
        _scrub_state.reset(token)


_N = TypeVar("_N")


class _ParsedCommand(Protocol):
    func: Callable[[argparse.Namespace], int]


class SecureArgumentParser(argparse.ArgumentParser):
    """An ``ArgumentParser`` whose diagnostics never repeat a value.

    argparse quotes the offending token straight back to the caller, so a
    mistyped ``--api-key <secret>`` lands in stderr verbatim and from there
    in shell history, CI logs and screenshots. Option names and the usage
    block are kept, since they carry no caller input and are what make the
    error actionable; every value the caller supplied is replaced.
    """

    @overload
    def parse_args(
        self,
        args: Iterable[str] | None = None,
        namespace: None = None,
    ) -> argparse.Namespace: ...

    @overload
    def parse_args(self, args: Iterable[str] | None, namespace: _N) -> _N: ...

    @overload
    def parse_args(self, *, namespace: _N) -> _N: ...

    def parse_args(
        self,
        args: Iterable[str] | None = None,
        namespace: _N | None = None,
    ) -> _N | argparse.Namespace:
        # ``parse_args`` reports unrecognized arguments itself, after
        # ``parse_known_args`` has returned and its scope has been undone,
        # so the scope has to cover this call too or that one diagnostic
        # echoes the leftover tokens verbatim.
        argv = _materialize_argv(args)
        handler_argv = tuple(sys.argv[1:] if argv is None else argv)
        with _argument_scrub_scope(self, argv):
            parsed = super().parse_args(argv, namespace)
            handler = getattr(parsed, "func", None)
            if callable(handler):
                command = cast(_ParsedCommand, parsed)
                command.func = _scoped_command_handler(self, handler_argv, handler)
            return parsed

    @overload
    def parse_known_args(
        self,
        args: Iterable[str] | None = None,
        namespace: None = None,
    ) -> tuple[argparse.Namespace, list[str]]: ...

    @overload
    def parse_known_args(
        self, args: Iterable[str] | None, namespace: _N
    ) -> tuple[_N, list[str]]: ...

    @overload
    def parse_known_args(self, *, namespace: _N) -> tuple[_N, list[str]]: ...

    def parse_known_args(
        self,
        args: Iterable[str] | None = None,
        namespace: _N | None = None,
    ) -> tuple[_N | argparse.Namespace, list[str]]:
        argv = _materialize_argv(args)
        handler_argv = tuple(sys.argv[1:] if argv is None else argv)
        with _argument_scrub_scope(self, argv):
            parsed, remaining = super().parse_known_args(argv, namespace)
            handler = getattr(parsed, "func", None)
            if callable(handler):
                command = cast(_ParsedCommand, parsed)
                command.func = _scoped_command_handler(self, handler_argv, handler)
            return parsed, remaining

    def error(self, message: str) -> NoReturn:
        super().error(_scrub_argv_values(message))


def _scoped_command_handler(
    parser: argparse.ArgumentParser,
    raw_argv: tuple[str, ...],
    handler: Callable[[argparse.Namespace], int],
) -> Callable[[argparse.Namespace], int]:
    """Keep caller-value scrubbing installed while a parsed handler runs."""

    def run(args: argparse.Namespace) -> int:
        with _argument_scrub_scope(parser, raw_argv):
            return handler(args)

    return run


def _reject_credential_arguments(raw_argv: Sequence[str]) -> None:
    """Refuse a credential-bearing flag before argparse can echo its value.

    The collectors read the credential from the environment and have no
    flag that accepts one, so any such flag is a mistake. Rejecting it here
    rather than letting it fall through to "unrecognized arguments" means
    the value is never formatted into a message in the first place, and the
    caller is told where the credential actually belongs.

    Scanning stops at a bare ``--``. Everything after it belongs to a
    recorded external command, not to this program, and ``llama-server``
    has its own ``--api-key``. Refusing that would leave no way to record
    such a run and would point the caller at a flag that does not exist on
    the subcommand they used. Those values are redacted where they are
    persisted instead.

    The flag is named from ``_CREDENTIAL_ARGUMENT_STEMS`` rather than from
    the caller's token, so no byte of the command line reaches stderr. The
    token that matched is, by the definition of this check, the one most
    likely to be holding a credential.
    """
    for token in raw_argv:
        if token == "--":
            return
        if not token.startswith("-"):
            continue
        canonical = _CREDENTIAL_ARGUMENT_STEMS.get(_option_stem(token))
        if canonical is None:
            continue
        print(
            f"llmtracefx-optimizer: error: {canonical} is not a supported "
            "option and a credential must never appear in a command line. "
            "Export the credential to an environment variable and name that "
            "variable with --api-key-env.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _parser_literals(parser: argparse.ArgumentParser) -> tuple[str, ...]:
    """Every option string and subcommand name this program defines.

    These are the parts of a diagnostic worth keeping, so they are
    collected once and put beyond the reach of the value scrub.
    """
    literals: set[str] = set()
    for action in parser._actions:
        literals.update(action.option_strings)
        choices = action.choices
        if isinstance(choices, dict):
            for name, subparser in choices.items():
                literals.add(name)
                if isinstance(subparser, argparse.ArgumentParser):
                    literals.update(_parser_literals(subparser))
        elif choices is not None:
            literals.update(choice for choice in choices if isinstance(choice, str))
    return tuple(sorted(literals, key=len, reverse=True))


def build_parser() -> argparse.ArgumentParser:
    parser = SecureArgumentParser(
        prog="llmtracefx-optimizer",
        description="Inference-optimizer foundation primitives for LLMTraceFX",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest_parser = subparsers.add_parser(
        "manifest", help="Collect a CPU-only environment manifest"
    )
    manifest_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Write manifest JSON to this path instead of stdout",
    )
    manifest_parser.set_defaults(func=_cmd_manifest)

    run_parser = subparsers.add_parser(
        "run", help="Run a configured experiment (warmups + measured repetitions)"
    )
    run_parser.add_argument(
        "--config", required=True, help="Path to a JSON (or YAML) runner config"
    )
    run_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run all repetitions even if already completed",
    )
    run_parser.set_defaults(func=_cmd_run)

    collect_mlx_parser = subparsers.add_parser(
        "collect-mlx",
        help="Run one local MLX-LM inference and record normalized evidence",
    )
    collect_mlx_parser.add_argument("--run-id", required=True)
    collect_mlx_parser.add_argument(
        "--model-path",
        required=True,
        help="Existing local MLX model directory; models are never downloaded",
    )
    collect_mlx_parser.add_argument("--model-id", required=True)
    collect_mlx_parser.add_argument("--model-revision", default=None)
    collect_mlx_parser.add_argument("--tokenizer-revision", default=None)
    collect_mlx_parser.add_argument("--quantization", default=None)
    collect_mlx_parser.add_argument(
        "--prompt-file",
        required=True,
        help="UTF-8 prompt file; prompt contents are hashed but not copied into the record",
    )
    collect_mlx_parser.add_argument("--output-dir", required=True)
    collect_mlx_parser.add_argument("--max-tokens", type=int, default=128)
    collect_mlx_parser.add_argument("--seed", type=int, default=0)
    collect_mlx_parser.add_argument("--temperature", type=float, default=0.0)
    collect_mlx_parser.add_argument("--top-p", type=float, default=1.0)
    collect_mlx_parser.add_argument(
        "--accelerator",
        default=None,
        help="Explicit accelerator name; otherwise MLX device_info is used",
    )
    collect_mlx_parser.add_argument(
        "--draft-model-path",
        default=None,
        help=(
            "Optional existing local MLX-LM draft model. This enables generic "
            "draft-model speculation, not native Qwen MTP."
        ),
    )
    collect_mlx_parser.add_argument("--num-draft-tokens", type=int, default=2)
    collect_mlx_parser.set_defaults(func=_cmd_collect_mlx)

    collect_api_parser = subparsers.add_parser(
        "collect-api",
        help=(
            "Stream one OpenAI-compatible chat completion and record "
            "normalized, credential-free evidence"
        ),
        # Prefix matching would let "--api-key <secret>" resolve to
        # "--api-key-env", which would then treat the secret as an
        # environment variable name and persist it.
        allow_abbrev=False,
    )
    collect_api_parser.add_argument("--run-id", required=True)
    collect_api_parser.add_argument(
        "--provider",
        default="z.ai",
        help="Short provider label recorded in evidence (never a secret)",
    )
    collect_api_parser.add_argument(
        "--endpoint",
        required=True,
        help=(
            "Full chat-completions URL, e.g. "
            "https://api.z.ai/api/paas/v4/chat/completions. Must be https for "
            "non-local hosts and must not embed credentials."
        ),
    )
    collect_api_parser.add_argument(
        "--model-id",
        required=True,
        help="Provider model ID, e.g. glm-5.3 or glm-5.3-flash",
    )
    collect_api_parser.add_argument(
        "--model-revision",
        default=None,
        help=(
            "Provider-side model build, when the provider exposes one. Hosted "
            "APIs usually do not, in which case leave it unset rather than "
            "guessing."
        ),
    )
    collect_api_parser.add_argument(
        "--prompt-file",
        required=True,
        help="UTF-8 prompt file; prompt contents are hashed but not copied into artifacts",
    )
    collect_api_parser.add_argument(
        "--system-prompt-file",
        default=None,
        help="Optional UTF-8 system prompt file; also hashed, never copied",
    )
    collect_api_parser.add_argument("--output-dir", required=True)
    collect_api_parser.add_argument(
        "--api-key-env",
        default="ZAI_API_KEY",
        help=(
            "Name of the environment variable holding the API key. Only the "
            "name is recorded; the value is never persisted, echoed or "
            "accepted as a command argument."
        ),
    )
    collect_api_parser.add_argument("--max-output-tokens", type=int, default=None)
    collect_api_parser.add_argument("--temperature", type=float, default=None)
    collect_api_parser.add_argument("--top-p", type=float, default=None)
    collect_api_parser.add_argument("--seed", type=int, default=None)
    collect_api_parser.add_argument(
        "--request-timeout",
        type=float,
        default=120.0,
        help="Per-request timeout in seconds; no retries are performed",
    )
    collect_api_parser.add_argument(
        "--retained-event-limit",
        type=int,
        default=DEFAULT_RETAINED_EVENT_LIMIT,
        help=(
            "How many per-event timing rows to keep in the timeline. The "
            "counters, the rates and the inter-token distribution stay exact "
            "past this bound; only the individual rows stop being retained, "
            "and the record says so."
        ),
    )
    collect_api_parser.add_argument(
        "--reasoning-effort",
        choices=GLM_REASONING_EFFORT_LEVELS,
        default=None,
        help=(
            "Provider-specific reasoning budget. Z.ai documents low/high/max "
            "for glm-5.3 and glm-5.3-flash, defaulting to max when unset."
        ),
    )
    collect_api_parser.add_argument(
        "--thinking",
        choices=THINKING_TYPES,
        default=None,
        help=(
            "Provider-specific thinking.type. Z.ai documents that glm-5.3 and "
            "glm-5.3-flash accept only 'enabled'."
        ),
    )
    collect_api_parser.add_argument(
        "--clear-thinking",
        choices=("true", "false"),
        default=None,
        help=(
            "Provider-specific thinking.clear_thinking. Controls whether "
            "reasoning_content from previous turns is cleared; it does not "
            "change whether this turn thinks. Unset means the provider default."
        ),
    )
    collect_api_parser.add_argument(
        "--provider-request-id",
        default=None,
        help="Optional caller-supplied provider request ID (Z.ai body request_id)",
    )
    collect_api_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate configuration and print the credential-free request plan "
            "without performing any network request"
        ),
    )
    collect_api_parser.add_argument(
        "--server-metrics-url",
        default=None,
        help=(
            "Optional Prometheus /metrics URL of the serving engine (vLLM, "
            "SGLang, llama.cpp --metrics, TensorRT-LLM /prometheus/metrics, "
            "a Dynamo frontend, legacy TGI). It is scraped before and after "
            "the request and the window is written to "
            f"{SERVER_METRICS_EVIDENCE_NAME}. Server-side numbers are only "
            "reported when the window provably contains this one request."
        ),
    )
    collect_api_parser.add_argument(
        "--server-metrics-runtime",
        choices=RUNTIME_CHOICES,
        default="auto",
        help=f"For --server-metrics-url. {RUNTIME_HELP}",
    )
    collect_api_parser.add_argument(
        "--server-metrics-worker-url",
        default=None,
        help=(
            "With a Dynamo frontend at --server-metrics-url, also scrape one "
            "worker's DYN_SYSTEM_PORT /metrics for the engine's own metrics. "
            "The worker window is nested under 'worker' with its own "
            "attribution."
        ),
    )
    collect_api_parser.add_argument(
        "--server-metrics-worker-runtime",
        choices=WORKER_RUNTIME_CHOICES,
        default="auto",
        help="Engine profile for --server-metrics-worker-url (default: detect)",
    )
    collect_api_parser.add_argument(
        "--server-metrics-assume-isolated",
        action="store_true",
        help=(
            "For servers with no request counter (llama.cpp), assert that no "
            "other traffic shared the window. Recorded as operator_asserted, "
            "never as measured attribution."
        ),
    )
    collect_api_parser.add_argument(
        "--server-metrics-settle-timeout",
        type=float,
        default=2.0,
        help=(
            "Seconds to keep re-scraping after the response while the server "
            "has not yet counted the request"
        ),
    )
    add_server_reported_arguments(collect_api_parser)
    collect_api_parser.set_defaults(func=_cmd_collect_api)
    add_collect_ollama_parser(subparsers)
    add_sweep_api_parser(subparsers)
    add_backend_sweep_parsers(subparsers)

    server_metrics_parser = subparsers.add_parser(
        "server-metrics",
        help=(
            "Snapshot a Prometheus /metrics endpoint and diff two snapshots "
            "into window evidence with an attribution check"
        ),
    )
    server_metrics_subparsers = server_metrics_parser.add_subparsers(
        dest="server_metrics_command", required=True
    )
    sm_snapshot_parser = server_metrics_subparsers.add_parser(
        "snapshot", help="Scrape one /metrics endpoint into a snapshot JSON file"
    )
    sm_snapshot_parser.add_argument(
        "--url",
        required=True,
        help="http(s) /metrics URL with no credentials, query or fragment",
    )
    sm_snapshot_parser.add_argument("--output", required=True)
    sm_snapshot_parser.add_argument(
        "--timeout", type=float, default=5.0, help="Scrape timeout in seconds"
    )
    sm_snapshot_parser.set_defaults(func=_cmd_server_metrics_snapshot)
    sm_diff_parser = server_metrics_subparsers.add_parser(
        "diff",
        help=(
            "Diff two snapshots. Exits 2 when the window cannot be attributed "
            "to the expected requests (contaminated, incomplete, reset, or "
            "unverifiable); the evidence is still written."
        ),
    )
    sm_diff_parser.add_argument("--before", required=True)
    sm_diff_parser.add_argument("--after", required=True)
    sm_diff_parser.add_argument(
        "--expected-requests",
        type=int,
        required=True,
        help="How many requests you sent inside the window (at least 1)",
    )
    sm_diff_parser.add_argument(
        "--runtime", choices=RUNTIME_CHOICES, default="auto", help=RUNTIME_HELP
    )
    sm_diff_parser.add_argument(
        "--assume-isolated",
        action="store_true",
        help=(
            "Assert the window had no other traffic when the server exposes "
            "no request counter; recorded as operator_asserted"
        ),
    )
    sm_diff_parser.add_argument(
        "--worker-before",
        default=None,
        help=(
            "Dynamo worker snapshot taken with --before; the engine window is "
            "nested under 'worker'. Exits 2 unless both windows are attributed."
        ),
    )
    sm_diff_parser.add_argument(
        "--worker-after", default=None, help="Worker snapshot taken with --after"
    )
    sm_diff_parser.add_argument(
        "--worker-runtime",
        choices=WORKER_RUNTIME_CHOICES,
        default="auto",
        help="Engine profile for the worker snapshots (default: detect)",
    )
    sm_diff_parser.add_argument("--output", default=None)
    sm_diff_parser.set_defaults(func=_cmd_server_metrics_diff)

    gate_parser = subparsers.add_parser(
        "gate",
        help=(
            "CI performance gate: compare candidate records with baseline "
            "records of the same workload and platform, or imported vLLM "
            "bench or AIPerf artifacts with imported artifacts. Exit 0 pass, "
            "1 regression, 2 inconclusive (too few runs, not comparable, "
            "or within noise)."
        ),
    )
    gate_parser.add_argument(
        "--baseline",
        nargs="+",
        required=True,
        help=(
            "Baseline record.json or imported artifact files, or directories "
            "(searched recursively)"
        ),
    )
    gate_parser.add_argument(
        "--candidate",
        nargs="+",
        required=True,
        help=(
            "Candidate record.json or imported artifact files, or directories "
            "(searched recursively)"
        ),
    )
    gate_parser.add_argument(
        "--metric",
        default="total",
        help=(
            "For records: total, model_load, tokenize, prefill or decode "
            "latency (lower is better), decode_tokens_per_second (higher is "
            "better), or energy, average_power or energy_per_output_token from "
            "a gpu_energy_evidence.json next to each record (lower is better; "
            "any run without a usable value makes the gate inconclusive); "
            "default total. For imported artifacts: "
            "<metric>.<statistic>, for example ttft_ms.p99 or "
            "server_ttft_ms.p99 (vLLM bench) or time_to_first_token.p99 (AIPerf)"
        ),
    )
    gate_parser.add_argument(
        "--max-regression",
        type=float,
        default=0.05,
        help="Allowed relative regression before failing (default 0.05 = 5%%)",
    )
    gate_parser.add_argument(
        "--min-repetitions",
        type=int,
        default=3,
        help="Usable runs required on each side (default 3, minimum 2)",
    )
    gate_parser.add_argument("--output", default=None, help="JSON report path")
    gate_parser.add_argument(
        "--summary-markdown",
        default=None,
        help="Append a Markdown summary, e.g. $GITHUB_STEP_SUMMARY",
    )
    gate_parser.set_defaults(func=_cmd_gate)

    import_parser = subparsers.add_parser(
        "import",
        help=(
            "Convert a saved vLLM bench serve, AIPerf, GuideLLM, SGLang "
            "bench_serving, trtllm-bench or llama-bench result, or the request "
            "spans an engine wrote to its OTLP trace, into an imported "
            "benchmark artifact that `gate` accepts; or a vendor verifier's "
            "results into an imported provider check. Values keep "
            "the source tool's provenance; nothing is measured or guessed."
        ),
    )
    import_subparsers = import_parser.add_subparsers(
        dest="import_command", required=True
    )
    for name, help_text in (
        ("vllm-bench", "a `vllm bench serve --save-result` JSON file"),
        ("aiperf", "an AIPerf profile_export_aiperf.json file"),
        ("guidellm", "a GuideLLM benchmarks.json report"),
        ("sglang-bench", "a SGLang bench_serving --output-file JSONL file"),
        ("trtllm-bench", "a trtllm-bench --report_json file"),
        ("llama-bench", "a llama.cpp llama-bench -o json or -o jsonl file"),
        (
            "vllm-otlp",
            "an OTLP/JSON trace file (Collector file exporter) holding vLLM "
            "llm_request spans",
        ),
        (
            "sglang-otlp",
            "an OTLP/JSON trace file (Collector file exporter) holding SGLang "
            "request root spans",
        ),
        (
            "trtllm-otlp",
            "an OTLP/JSON trace file (Collector file exporter) holding "
            "TensorRT-LLM llm_request spans",
        ),
    ):
        import_tool_parser = import_subparsers.add_parser(
            name,
            help=f"Import {help_text}. Exit 0 imported, 2 refused, 1 write error.",
        )
        import_tool_parser.add_argument("source", help=f"Path to {help_text}")
        import_tool_parser.add_argument(
            "--output",
            default=None,
            help="Write the artifact here instead of stdout",
        )
        if name == "aiperf":
            import_tool_parser.add_argument(
                "--records",
                default=None,
                metavar="PROFILE_EXPORT_JSONL",
                help=(
                    "AIPerf per-request profile_export.jsonl from the same run "
                    "(--export-level records). LLMTraceFX then computes the "
                    "percentiles, confidence intervals and throughput itself."
                ),
            )
            for target, label in (
                ("ttft", "time to first token"),
                ("tpot", "time per output token"),
                ("e2e", "request latency"),
            ):
                import_tool_parser.add_argument(
                    f"--slo-{target}-ms",
                    type=float,
                    default=None,
                    help=f"Goodput target for {label} in ms (needs --records)",
                )
        if name == "guidellm":
            import_tool_parser.add_argument(
                "--benchmark",
                type=int,
                default=None,
                metavar="INDEX",
                help=(
                    "Which benchmark to import, counted from 0, when the "
                    "report holds more than one (a sweep or several rates)"
                ),
            )
        if name == "sglang-bench":
            import_tool_parser.add_argument(
                "--benchmark",
                type=int,
                default=None,
                metavar="INDEX",
                help=(
                    "Which run to import, counted from 0, when the file holds "
                    "more than one line (bench_serving appends each run)"
                ),
            )
        if name == "trtllm-bench":
            import_tool_parser.add_argument(
                "--concurrency",
                type=int,
                default=None,
                metavar="N",
                help=(
                    "The --concurrency the run used, which the report does not "
                    "record (0 or less for unlimited). If the run did not set "
                    "it, pass 0 for throughput and 1 for latency, the "
                    "trtllm-bench defaults. Without it the gate will not use "
                    "the file."
                ),
            )
        if name == "llama-bench":
            import_tool_parser.add_argument(
                "--benchmark",
                type=int,
                default=None,
                metavar="INDEX",
                help=(
                    "Which test to import, counted from 0, when the file holds "
                    "more than one (llama-bench writes one per setting, for "
                    "example pp512 and tg128)"
                ),
            )
        if name == "vllm-otlp":
            import_tool_parser.add_argument(
                "--model",
                required=True,
                help="Served model id; vLLM's llm_request span does not name it",
            )
        if name == "trtllm-otlp":
            import_tool_parser.add_argument(
                "--model",
                required=True,
                help=(
                    "Served model id; TensorRT-LLM's llm_request span does not "
                    "name it"
                ),
            )
        if name == "sglang-otlp":
            import_tool_parser.add_argument(
                "--model",
                default=None,
                help=(
                    "Served model id; needed only when no span names it in "
                    "gen_ai.response.model, and refused if it differs"
                ),
            )
            import_tool_parser.add_argument(
                "--first-token-timed",
                action="store_true",
                help=(
                    "Map ttft_ms, prefill_time_ms and decode_time_ms. Pass only "
                    "if every client streamed or SGLang ran with "
                    "--enable-metrics; otherwise SGLang times a non-streaming "
                    "request's first token at its first output batch"
                ),
            )
        import_tool_parser.set_defaults(func=_cmd_import)
    vendor_parser = import_subparsers.add_parser(
        "k2-vendor-verifier",
        help=(
            "a MoonshotAI K2-Vendor-Verifier results.jsonl, into an imported "
            "provider check that `verify-provider report --imported` prints "
            "and `gate` refuses"
        ),
    )
    vendor_parser.add_argument(
        "source", help="results.jsonl from tool_calls_eval.py --output"
    )
    vendor_parser.add_argument(
        "--provider",
        required=True,
        help=(
            "Label for the provider the run tested (lowercase letters, digits, "
            "'.', '_', '-'); K2VV does not record it"
        ),
    )
    vendor_parser.add_argument(
        "--summary",
        default=None,
        help=(
            "The run's summary.json; every count must match the records, "
            "which shows that no request is missing"
        ),
    )
    vendor_parser.add_argument(
        "--reference",
        default=None,
        help=(
            "results.jsonl from a reference run of the same samples, usually "
            "the vendor's own API; adds tool-call precision, recall and F1"
        ),
    )
    vendor_parser.add_argument(
        "--output", default=None, help="Write JSON here instead of stdout"
    )
    vendor_parser.set_defaults(func=_cmd_import_vendor_verifier)

    export_parser = subparsers.add_parser(
        "export",
        help=(
            "Export one ExperimentRecord as OTLP/JSON spans or a Chrome/"
            "Perfetto trace, one record or a load sweep as a Perfetto "
            "protobuf trace, many records as OTLP/JSON GenAI histograms, a "
            "load sweep as llm-d Benchmark Report v0.2, or an imported run as "
            "a hash-bound result bundle. Deterministic: IDs derive from the "
            "input."
        ),
    )
    export_subparsers = export_parser.add_subparsers(
        dest="export_command", required=True
    )
    for name, help_text in (
        (
            "otlp",
            "OTLP/JSON (JSON Lines) using the OpenTelemetry GenAI semantic "
            "conventions; readable by the Collector otlp_json_file receiver",
        ),
        (
            "perfetto",
            "Chrome trace event JSON for ui.perfetto.dev or chrome://tracing",
        ),
    ):
        export_format_parser = export_subparsers.add_parser(name, help=help_text)
        export_format_parser.add_argument(
            "--record", required=True, help="ExperimentRecord JSON (record.json)"
        )
        export_format_parser.add_argument(
            "--api-evidence",
            default=None,
            help="collect-api api_evidence.json for the same run (adds phases)",
        )
        export_format_parser.add_argument(
            "--server-metrics",
            default=None,
            help=(
                f"{SERVER_METRICS_EVIDENCE_NAME} or `server-metrics diff` "
                "output whose window brackets the run"
            ),
        )
        export_format_parser.add_argument(
            "--gpu-energy",
            default=None,
            help="`gpu-energy record` evidence whose window brackets the run",
        )
        export_format_parser.add_argument("--output", required=True)
        export_format_parser.add_argument(
            "--include-paths",
            action="store_true",
            help="Keep local model paths instead of reducing them to basenames",
        )
        export_format_parser.set_defaults(func=_cmd_export)
    proto_parser = export_subparsers.add_parser(
        "perfetto-proto",
        help=(
            "Native Perfetto protobuf (.pftrace): one run, or a load sweep with "
            "every request, dispatch lag flows, in-flight and GPU power counters"
        ),
    )
    proto_source = proto_parser.add_mutually_exclusive_group(required=True)
    proto_source.add_argument("--record", help="ExperimentRecord JSON (record.json)")
    proto_source.add_argument(
        "--sweep",
        help=f"{SWEEP_FILE_NAME} from `load sweep`, or the directory holding it",
    )
    proto_parser.add_argument(
        "--api-evidence",
        default=None,
        help="collect-api api_evidence.json for the same run (adds phases)",
    )
    proto_parser.add_argument(
        "--server-metrics",
        default=None,
        help=(
            f"{SERVER_METRICS_EVIDENCE_NAME} or `server-metrics diff` "
            "output whose window brackets the run"
        ),
    )
    proto_parser.add_argument(
        "--gpu-energy",
        default=None,
        help=(
            "`gpu-energy record` evidence; its power samples become counter "
            "tracks when its window brackets the run or sweep"
        ),
    )
    proto_parser.add_argument("--output", required=True)
    proto_parser.add_argument(
        "--include-paths",
        action="store_true",
        help="Keep local model paths instead of reducing them to basenames",
    )
    proto_parser.set_defaults(func=_cmd_export)
    export_metrics_parser = export_subparsers.add_parser(
        "otlp-metrics",
        help=(
            "Aggregate API runs into OTLP/JSON GenAI histograms (duration, "
            "time to first chunk, tokens, server TTFT and TPOT)"
        ),
    )
    export_metrics_parser.add_argument(
        "inputs",
        nargs="+",
        help=(
            "record.json files or directories searched for record.json; "
            f"api_evidence.json, {SERVER_METRICS_EVIDENCE_NAME} and "
            "gpu_energy_evidence.json next to each record are used when present"
        ),
    )
    export_metrics_parser.add_argument("--output", required=True)
    export_metrics_parser.add_argument(
        "--include-paths",
        action="store_true",
        help="Keep local model paths instead of reducing them to basenames",
    )
    export_metrics_parser.set_defaults(func=_cmd_export_metrics)
    export_report_parser = export_subparsers.add_parser(
        "benchmark-report",
        help=(
            "Write a load sweep as llm-d Benchmark Report v0.2 JSON, one file "
            "per point, leaving out fields the sweep did not measure"
        ),
    )
    export_report_parser.add_argument(
        "sweep", help="sweep.json from sweep-api or another sweep, or its directory"
    )
    export_report_parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for benchmark_report_v0_2_pNN.json files",
    )
    export_report_parser.set_defaults(func=_cmd_export_benchmark_report)
    add_export_bundle_parser(export_subparsers)

    add_replay_parser(subparsers)
    add_verify_parser(subparsers)
    add_verify_provider_parser(subparsers)
    add_audit_engine_parser(subparsers)
    add_ollama_exporter_parser(subparsers)

    native_mtp_parser = subparsers.add_parser(
        "native-mtp",
        help="Native Qwen MTP capability report / evidence collection",
    )
    native_mtp_subparsers = native_mtp_parser.add_subparsers(
        dest="native_mtp_command", required=True
    )

    capability_parser = native_mtp_subparsers.add_parser(
        "capability-report",
        help=(
            "Report whether this environment can produce trustworthy "
            "native-MTP evidence for a local checkpoint's architecture "
            "family (exit 0 if supported, 3 if not, 1 on error)"
        ),
    )
    capability_parser.add_argument(
        "--target-model-path",
        required=True,
        help="Existing local target checkpoint directory containing config.json",
    )
    capability_parser.add_argument(
        "--output",
        default=None,
        help="Write the capability report JSON to this path instead of stdout",
    )
    capability_parser.set_defaults(func=_cmd_native_mtp_capability_report)

    native_mtp_collect_parser = native_mtp_subparsers.add_parser(
        "collect",
        help=(
            "Validate a target/sidecar checkpoint pair and either collect "
            "native-MTP evidence or record an explicit unsupported result"
        ),
    )
    native_mtp_collect_parser.add_argument("--run-id", required=True)
    native_mtp_collect_parser.add_argument(
        "--target-model-path",
        required=True,
        help="Existing local target MLX checkpoint; never downloaded",
    )
    native_mtp_collect_parser.add_argument(
        "--mtp-sidecar-path",
        required=True,
        help="Existing local MTP sidecar/drafter checkpoint; never downloaded",
    )
    native_mtp_collect_parser.add_argument("--model-id", required=True)
    native_mtp_collect_parser.add_argument("--model-revision", default=None)
    native_mtp_collect_parser.add_argument("--tokenizer-revision", default=None)
    native_mtp_collect_parser.add_argument("--quantization", default=None)
    native_mtp_collect_parser.add_argument(
        "--prompt-file",
        required=True,
        help="UTF-8 prompt file; prompt contents are hashed but not copied into the record",
    )
    native_mtp_collect_parser.add_argument("--output-dir", required=True)
    native_mtp_collect_parser.add_argument("--max-tokens", type=int, default=128)
    native_mtp_collect_parser.add_argument("--seed", type=int, default=0)
    native_mtp_collect_parser.add_argument("--configured-depth", type=int, default=2)
    native_mtp_collect_parser.add_argument(
        "--accelerator",
        default=None,
        help="Explicit accelerator name; otherwise left unset",
    )
    native_mtp_collect_parser.set_defaults(func=_cmd_native_mtp_collect)

    add_gpu_energy_parser(subparsers)

    instruments_parser = subparsers.add_parser(
        "instruments",
        help=(
            "Apple Instruments (xctrace) capability report, dry-run plan, "
            "Metal trace recording, and trace import"
        ),
    )
    instruments_subparsers = instruments_parser.add_subparsers(
        dest="instruments_command", required=True
    )

    instruments_capability_parser = instruments_subparsers.add_parser(
        "capability",
        help=(
            "Report whether xctrace can record the requested template here "
            "(exit 0 if supported, 3 if not, 1 on error)"
        ),
    )
    instruments_capability_parser.add_argument(
        "--template",
        default=METAL_SYSTEM_TRACE_TEMPLATE,
        help="Instruments template to check for (default: %(default)s)",
    )
    instruments_capability_parser.add_argument(
        "--output",
        default=None,
        help="Write the capability report JSON to this path instead of stdout",
    )
    instruments_capability_parser.set_defaults(func=_cmd_instruments_capability)

    instruments_plan_parser = instruments_subparsers.add_parser(
        "plan",
        help=(
            "Dry run: validate the recording, print the exact argv and "
            "output paths, and execute nothing (exit 0 if ready, 3 if a "
            "prerequisite is unmet)"
        ),
    )
    instruments_plan_parser.add_argument("--output-trace", required=True)
    instruments_plan_parser.add_argument("--output-dir", required=True)
    instruments_plan_parser.add_argument(
        "--template", default=METAL_SYSTEM_TRACE_TEMPLATE
    )
    instruments_plan_parser.add_argument(
        "--time-limit",
        default="60s",
        help="xctrace --time-limit value, e.g. 30s or 2m (default: %(default)s)",
    )
    instruments_plan_parser.add_argument(
        "target_command",
        nargs=argparse.REMAINDER,
        help="-- followed by the program to profile and its arguments",
    )
    instruments_plan_parser.set_defaults(func=_cmd_instruments_plan)

    instruments_record_parser = instruments_subparsers.add_parser(
        "record",
        help=(
            "Record a Metal trace of a locally supplied command, then "
            "export and parse it into canonical evidence"
        ),
    )
    instruments_record_parser.add_argument(
        "--output-trace",
        required=True,
        help="Path ending in .trace. Refused if anything already exists there",
    )
    instruments_record_parser.add_argument("--output-dir", required=True)
    instruments_record_parser.add_argument(
        "--template", default=METAL_SYSTEM_TRACE_TEMPLATE
    )
    instruments_record_parser.add_argument("--time-limit", default="60s")
    instruments_record_parser.add_argument(
        "--table-schema",
        default=DEFAULT_TABLE_SCHEMA,
        help="Trace table to export after recording (default: %(default)s)",
    )
    instruments_record_parser.add_argument(
        "--no-export",
        action="store_true",
        help="Record only; do not export or parse any table",
    )
    instruments_record_parser.add_argument(
        "target_command",
        nargs=argparse.REMAINDER,
        help="-- followed by the program to profile and its arguments",
    )
    instruments_record_parser.set_defaults(func=_cmd_instruments_record)

    instruments_import_parser = instruments_subparsers.add_parser(
        "import",
        help=(
            "Export and parse an existing .trace bundle into canonical "
            "Instruments evidence"
        ),
    )
    instruments_import_parser.add_argument(
        "--trace", required=True, help="Existing .trace bundle to read"
    )
    instruments_import_parser.add_argument("--output-dir", required=True)
    instruments_import_parser.add_argument(
        "--template", default=METAL_SYSTEM_TRACE_TEMPLATE
    )
    instruments_import_parser.add_argument(
        "--table-schema", default=DEFAULT_TABLE_SCHEMA
    )
    instruments_import_parser.add_argument(
        "--no-export",
        action="store_true",
        help="Read the table of contents only; export no table",
    )
    instruments_import_parser.set_defaults(func=_cmd_instruments_import)

    parse_parser = subparsers.add_parser(
        "parse-llama-cpp",
        help="Convert llama.cpp text output into a canonical ExperimentRecord",
    )
    parse_parser.add_argument("--run-id", required=True)
    parse_parser.add_argument("--model-id", required=True)
    parse_parser.add_argument("--model-revision", default=None)
    parse_parser.add_argument("--tokenizer-revision", default=None)
    parse_parser.add_argument("--quantization", default=None)
    parse_parser.add_argument("--runtime-version", default=None)
    parse_parser.add_argument("--runtime-git-revision", default=None)
    parse_parser.add_argument(
        "--accelerator",
        default=None,
        help=(
            "Explicit accelerator/GPU name (e.g. 'Apple M5 Pro', 'NVIDIA RTX 4090'). "
            "Takes precedence over any device name llama.cpp reports in its own "
            "output; if omitted, the parsed device hint (when present) is used "
            "instead so comparability checks can tell different accelerators apart."
        ),
    )
    parse_parser.add_argument(
        "--speculative-method",
        default=None,
        help="e.g. 'mtp' -- only used if speculative counters are present",
    )
    parse_parser.add_argument(
        "--stdout-file", default=None, help="Path to captured stdout text"
    )
    parse_parser.add_argument(
        "--stderr-file", default=None, help="Path to captured stderr text"
    )
    parse_parser.add_argument(
        "llama_command",
        nargs=argparse.REMAINDER,
        metavar="-- COMMAND [ARGS ...]",
        help=(
            "Exact command/args that were run, after a literal '--' separator, "
            "e.g. `... --run-id x -- llama-cli -m model.gguf -p prompt`"
        ),
    )
    parse_parser.add_argument("--warmup-repetitions", type=int, default=0)
    parse_parser.add_argument("--measured-repetitions", type=int, default=1)
    parse_parser.add_argument("--repetition-index", type=int, default=0)
    parse_parser.add_argument(
        "--output",
        default=None,
        help="Write the ExperimentRecord JSON to this path instead of stdout",
    )
    parse_parser.set_defaults(func=_cmd_parse_llama_cpp)

    doctor_parser = subparsers.add_parser("doctor", help="Evidence-based diagnostics")
    doctor_subparsers = doctor_parser.add_subparsers(
        dest="doctor_command", required=True
    )
    speculative_parser = doctor_subparsers.add_parser(
        "speculative",
        help="Diagnose whether speculative decoding/MTP is a net regression",
    )
    speculative_parser.add_argument(
        "--baseline",
        nargs="+",
        required=True,
        help="ExperimentRecord JSON files for autoregressive baseline runs",
    )
    speculative_parser.add_argument(
        "--speculative",
        nargs="+",
        required=True,
        help=(
            "ExperimentRecord JSON files for speculative-decoding runs. A "
            f"{SERVER_METRICS_EVIDENCE_NAME} next to a record supplies the "
            "server's acceptance counters for that run"
        ),
    )
    speculative_parser.add_argument("--min-repetitions", type=int, default=2)
    speculative_parser.add_argument("--relative-threshold", type=float, default=0.03)
    speculative_parser.set_defaults(func=_cmd_doctor_speculative)

    workloads_parser = subparsers.add_parser(
        "workloads",
        help="Deterministic code/JSON/reasoning workload matrix and evaluators",
    )
    workloads_subparsers = workloads_parser.add_subparsers(
        dest="workloads_command", required=True
    )

    workload_pack_help = (
        "Path to a JSON workload pack of your own workloads (see "
        "examples/optimizer/workload-pack-support-triage.json). Its workloads are used instead of the "
        "built-in catalog"
    )

    list_parser = workloads_subparsers.add_parser(
        "list", help="List the pinned workload catalog, or a workload pack"
    )
    list_parser.add_argument("--workload-pack", default=None, help=workload_pack_help)
    list_parser.set_defaults(func=_cmd_workloads_list)

    validate_pack_parser = workloads_subparsers.add_parser(
        "validate-pack",
        help=(
            "Validate a workload pack and print its SHA-256 and the "
            "content-bound version of each workload"
        ),
    )
    validate_pack_parser.add_argument("pack", help="Path to the workload pack JSON")
    validate_pack_parser.set_defaults(func=_cmd_workloads_validate_pack)

    matrix_parser = workloads_subparsers.add_parser(
        "generate-matrix",
        help=(
            "Materialize the deterministic (workload, context tier, decode "
            "mode) matrix, prompts, and planned commands. Dry-run only: "
            "never loads a model or downloads weights."
        ),
    )
    matrix_parser.add_argument("--model-id", required=True)
    matrix_parser.add_argument(
        "--model-family",
        required=True,
        help=(
            "Architecture family (e.g. 'qwen3_next'), used to determine "
            "which native-MTP rows are runnable via capability detection"
        ),
    )
    matrix_parser.add_argument("--output-dir", required=True)
    matrix_parser.add_argument(
        "--target-model-path",
        default=None,
        help="Existing local target checkpoint path for the planned commands",
    )
    matrix_parser.add_argument(
        "--mtp-sidecar-path",
        default=None,
        help="Existing local MTP sidecar checkpoint path for the planned commands",
    )
    matrix_parser.add_argument(
        "--context-tiers",
        nargs="+",
        choices=[tier.value for tier in ContextTier],
        default=None,
        help="Subset of context tiers to plan for (default: all)",
    )
    matrix_parser.add_argument("--max-tokens", type=int, default=128)
    matrix_parser.add_argument(
        "--workload-pack",
        default=None,
        help=(
            f"{workload_pack_help}. The pack is embedded in manifest.json, so "
            "later run and run-api calls do not need the file"
        ),
    )
    matrix_parser.set_defaults(func=_cmd_workloads_generate_matrix)

    evaluate_parser = workloads_subparsers.add_parser(
        "evaluate",
        help="Run the deterministic evaluator for one workload against a response",
    )
    evaluate_parser.add_argument("--workload-id", required=True)
    evaluate_parser.add_argument(
        "--response-file", required=True, help="Path to the model's response text"
    )
    evaluate_parser.add_argument(
        "--workload-pack", default=None, help=workload_pack_help
    )
    evaluate_parser.set_defaults(func=_cmd_workloads_evaluate)

    run_parser = workloads_subparsers.add_parser(
        "run",
        help=(
            "Execute selected runnable matrix rows through the MLX-LM "
            "collector and evaluate them deterministically"
        ),
    )
    run_parser.add_argument(
        "--matrix",
        required=True,
        help="Path to a `workloads generate-matrix` manifest.json",
    )
    run_parser.add_argument(
        "--model-path",
        default=None,
        help=(
            "Existing local target MLX model directory; required unless "
            "--dry-run (models are never downloaded)"
        ),
    )
    run_parser.add_argument(
        "--draft-model-path",
        default=None,
        help=(
            "Optional existing local MLX draft model; enables generic "
            "draft-model speculation on selected autoregressive rows, "
            "never on native-mtp rows"
        ),
    )
    run_parser.add_argument("--num-draft-tokens", type=int, default=2)
    run_parser.add_argument("--output-dir", required=True)
    run_parser.add_argument(
        "--run-id", nargs="+", default=None, help="Select specific run_id(s)"
    )
    run_parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        choices=[category.value for category in WorkloadCategory],
        help="Filter selected rows by workload category",
    )
    run_parser.add_argument(
        "--context-tier",
        nargs="+",
        default=None,
        choices=[tier.value for tier in ContextTier],
        help="Filter selected rows by context tier",
    )
    run_parser.add_argument(
        "--mode",
        nargs="+",
        default=None,
        choices=[DECODE_MODE_AUTOREGRESSIVE, DECODE_MODE_NATIVE_MTP],
        help=(
            "Filter selected rows by decode mode; native-mtp rows are "
            "always rejected as unsupported, never executed"
        ),
    )
    run_parser.add_argument("--seed", type=int, default=0)
    run_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run all selected rows even if a hash-matching completed artifact exists",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Print selected rows, required local model paths, expected "
            "artifacts, and blockers without loading any model"
        ),
    )
    run_parser.set_defaults(func=_cmd_workloads_run)

    run_api_parser = workloads_subparsers.add_parser(
        "run-api",
        help=(
            "Execute selected runnable matrix rows against an "
            "OpenAI-compatible streaming API and evaluate them deterministically"
        ),
        # Same reasoning as `collect-api`: prefix matching would let
        # "--api-key <secret>" resolve to "--api-key-env" and persist the
        # secret as though it were a variable name.
        allow_abbrev=False,
    )
    run_api_parser.add_argument(
        "--matrix",
        required=True,
        help="Path to a `workloads generate-matrix` manifest.json",
    )
    run_api_parser.add_argument("--output-dir", required=True)
    run_api_parser.add_argument(
        "--profile",
        choices=PROFILE_NAMES,
        default=None,
        help=(
            "Named provider profile supplying --provider/--endpoint/"
            "--api-key-env defaults. Any of them may still be given "
            "explicitly to override the profile, and an unlisted provider "
            "works by giving all three without --profile. See "
            "`workloads list-api-profiles`."
        ),
    )
    run_api_parser.add_argument(
        "--provider",
        default=None,
        help="Short provider label recorded in evidence (never a secret)",
    )
    run_api_parser.add_argument(
        "--endpoint",
        default=None,
        help=(
            "Full chat-completions URL. Must be https for non-local hosts "
            "and must not embed credentials."
        ),
    )
    run_api_parser.add_argument(
        "--model-id",
        required=True,
        help=(
            "Provider model ID, e.g. z-ai/glm-5.3 on OpenRouter or glm-5.3 "
            "on Z.ai. This is the provider-side model, not the matrix's "
            "local model_id."
        ),
    )
    run_api_parser.add_argument(
        "--model-revision",
        default=None,
        help=(
            "Provider-side model build, when the provider exposes one. "
            "Hosted APIs usually do not, in which case leave it unset "
            "rather than guessing."
        ),
    )
    run_api_parser.add_argument(
        "--api-key-env",
        default=None,
        help=(
            "Name of the environment variable holding the API key. Only the "
            "name is recorded; the value is never persisted, echoed or "
            "accepted as a command argument."
        ),
    )
    run_api_parser.add_argument(
        "--system-prompt-file",
        default=None,
        help="Optional UTF-8 system prompt file; hashed into evidence, never copied",
    )
    run_api_parser.add_argument("--temperature", type=float, default=None)
    run_api_parser.add_argument("--top-p", type=float, default=None)
    run_api_parser.add_argument("--seed", type=int, default=None)
    run_api_parser.add_argument(
        "--request-timeout",
        type=float,
        default=120.0,
        help="Per-request timeout in seconds; no retries are performed",
    )
    run_api_parser.add_argument(
        "--top-logprobs",
        type=int,
        default=None,
        metavar="K",
        help=(
            f"Ask for each generated token's logprob and its top K "
            f"alternatives (1 to {MAX_TOP_LOGPROBS}) and record them in each "
            "row's api_evidence.json, for compare-ab's logprob agreement. "
            "Part of the request, so rows collected without it are sent "
            "again rather than resumed."
        ),
    )
    run_api_parser.add_argument(
        "--engine-probe",
        choices=ENGINE_PROBES,
        default=None,
        help=(
            "Record the serving engine's settings in each row's record by "
            "reading the engine's own endpoints beside --endpoint: vLLM's "
            "vllm:cache_config_info metric and /version, or SGLang's "
            "/server_info. Read just before each request; if the first read "
            "fails, the run stops before sending anything. compare-ab then "
            "treats a difference there as a confound."
        ),
    )
    run_api_parser.add_argument(
        "--engine-config",
        default=None,
        metavar="FILE",
        help=(
            "JSON object of engine settings to record in each row's record, "
            "for an engine without a probe or a setting the probe does not "
            "read. Nested objects become dotted keys. With --engine-probe, a "
            "declared value that disagrees with the probed one makes that "
            "row's capture fail."
        ),
    )
    run_api_parser.add_argument(
        "--max-stream-events",
        type=int,
        default=DEFAULT_MAX_STREAM_EVENTS,
        help=(
            "Ceiling on dispatched SSE events per row, counting the "
            "terminal sentinel. A stream that exceeds it is abandoned, and "
            "the row fails as truncated rather than being graded. Chunks "
            "that dispatch no event, such as keepalive comments, are not "
            "charged, so the verdict does not depend on how the network "
            "split the body."
        ),
    )
    run_api_parser.add_argument(
        "--reasoning-effort",
        choices=GLM_REASONING_EFFORT_LEVELS,
        default=None,
        help=(
            "Provider-specific reasoning budget. Never a substitute for a "
            "native-mtp row, which stays unsupported."
        ),
    )
    run_api_parser.add_argument(
        "--thinking",
        choices=THINKING_TYPES,
        default=None,
        help="Provider-specific thinking.type",
    )
    run_api_parser.add_argument(
        "--clear-thinking",
        choices=("true", "false"),
        default=None,
        help=(
            "Provider-specific thinking.clear_thinking. Controls whether "
            "reasoning_content from previous turns is cleared; it does not "
            "change whether this turn thinks."
        ),
    )
    run_api_parser.add_argument(
        "--provider-request-id",
        default=None,
        help="Optional caller-supplied provider request ID",
    )
    run_api_parser.add_argument(
        "--route-provider",
        action="append",
        default=None,
        help=(
            "Exact gateway provider endpoint slug to try, in order. Repeat to "
            "supply more than one. Routing constraints are persisted in the "
            "request identity."
        ),
    )
    run_api_parser.add_argument(
        "--disable-provider-fallbacks",
        action="store_true",
        help="Refuse gateway fallback outside --route-provider",
    )
    run_api_parser.add_argument(
        "--require-provider-parameters",
        action="store_true",
        help="Route only to endpoints supporting every requested parameter",
    )
    run_api_parser.add_argument(
        "--max-provider-prompt-price",
        type=float,
        default=None,
        help="Gateway maximum prompt price in USD per million tokens",
    )
    run_api_parser.add_argument(
        "--max-provider-completion-price",
        type=float,
        default=None,
        help="Gateway maximum completion price in USD per million tokens",
    )
    run_api_parser.add_argument(
        "--budget-plan",
        default=None,
        help=(
            "Immutable whole-experiment budget plan. Execution is fail-closed "
            "at a USD 5 application-state cap while the ledger and its external "
            "anchor remain intact."
        ),
    )
    run_api_parser.add_argument(
        "--budget-ledger",
        default=None,
        help="Atomic sealed ledger shared by every request in the budget plan",
    )
    run_api_parser.add_argument(
        "--budget-request-id",
        default=None,
        help=(
            "Unique authorized request ID for this one-row invocation; an ID "
            "can never be attempted twice"
        ),
    )
    run_api_parser.add_argument(
        "--run-id", nargs="+", default=None, help="Select specific run_id(s)"
    )
    run_api_parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        choices=[category.value for category in WorkloadCategory],
        help="Filter selected rows by workload category",
    )
    run_api_parser.add_argument(
        "--context-tier",
        nargs="+",
        default=None,
        choices=[tier.value for tier in ContextTier],
        help="Filter selected rows by context tier",
    )
    run_api_parser.add_argument(
        "--mode",
        nargs="+",
        default=None,
        choices=[DECODE_MODE_AUTOREGRESSIVE, DECODE_MODE_NATIVE_MTP],
        help=(
            "Filter selected rows by decode mode; native-mtp rows are always "
            "rejected as unsupported and are never remapped onto API "
            "reasoning settings"
        ),
    )
    run_api_parser.add_argument(
        "--no-resume",
        action="store_true",
        help=(
            "Re-run all selected rows even if a complete, hash-verified "
            "artifact set exists"
        ),
    )
    run_api_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate selection and configuration, then print and write the "
            "credential-free request plan without performing any network "
            "request"
        ),
    )
    run_api_parser.set_defaults(func=_cmd_workloads_run_api)

    abandon_parser = workloads_subparsers.add_parser(
        "abandon-budget-request",
        help=(
            "Record that a budget-gated request claimed but never settled, "
            "because its process died, will never settle. Its full ceiling "
            "stays charged, its request ID can never be retried, and later "
            "requests for the same model are allowed again."
        ),
    )
    abandon_parser.add_argument(
        "--budget-plan", required=True, help="Immutable budget plan of the ledger"
    )
    abandon_parser.add_argument(
        "--budget-ledger", required=True, help="Sealed budget ledger to update"
    )
    abandon_parser.add_argument(
        "--budget-request-id",
        required=True,
        help="Request ID whose entry is still attempted",
    )
    abandon_parser.add_argument(
        "--reason",
        required=True,
        help="Why the request will never settle; recorded in the ledger events",
    )
    abandon_parser.set_defaults(func=_cmd_workloads_abandon_budget_request)

    list_profiles_parser = workloads_subparsers.add_parser(
        "list-api-profiles",
        help="Print the documented OpenAI-compatible provider profiles as JSON",
    )
    list_profiles_parser.set_defaults(func=_cmd_workloads_list_api_profiles)

    summarize_parser = workloads_subparsers.add_parser(
        "summarize",
        help="Aggregate pass rate/throughput/status counts across a `workloads run` results directory",
    )
    summarize_parser.add_argument(
        "--results", required=True, help="The --output-dir passed to `workloads run`"
    )
    summarize_parser.add_argument(
        "--output",
        default=None,
        help="Write the summary JSON to this path instead of stdout",
    )
    summarize_parser.set_defaults(func=_cmd_workloads_summarize)

    tune_parser = subparsers.add_parser(
        "tune",
        help=(
            "Offline, evidence-constrained recommendation of the fastest "
            "verified configuration for a workload/hardware target. Reads "
            "already-collected `workloads run` verification.json + "
            "final_record.json artifacts; never loads a model, requires a "
            "GPU, or executes a benchmark."
        ),
    )
    tune_parser.add_argument(
        "--results",
        nargs="+",
        required=True,
        help="One or more `workloads run --output-dir` results directories",
    )
    tune_parser.add_argument(
        "--policy",
        required=True,
        help="Path to a tune policy JSON/YAML file (objective + constraints)",
    )
    tune_parser.add_argument(
        "--output",
        default=None,
        help="Atomically write the full tune report JSON to this path",
    )
    tune_parser.add_argument(
        "--explain",
        action="store_true",
        help=(
            "Print every violated constraint for every rejected candidate "
            "and the full accepted-candidate ranking (default: a concise "
            "summary with only the top rejection reason per candidate)"
        ),
    )
    tune_parser.set_defaults(func=_cmd_tune)

    tune_report_parser = subparsers.add_parser(
        "tune-report",
        help=(
            "Render a `tune` JSON report as a single, self-contained, "
            "portable HTML file (inline CSS, no JavaScript, no CDN, works "
            "offline). Never re-scores or re-computes anything; purely a "
            "read-only view over an already-produced tune report."
        ),
    )
    tune_report_parser.add_argument(
        "--input",
        required=True,
        help="Path to a `tune --output` JSON report",
    )
    tune_report_parser.add_argument(
        "--output",
        required=True,
        help="Path to atomically write the rendered HTML report to",
    )
    tune_report_parser.add_argument(
        "--include-paths",
        action="store_true",
        help=(
            "Include full local artifact paths (results directories, "
            "verification.json/final_record.json paths) as plain text. "
            "Default: redact every path to a basename/stable "
            "`runs/<run_id>/<file>` label so the report is safe to share "
            "without leaking a user's home directory layout."
        ),
    )
    tune_report_parser.set_defaults(func=_cmd_tune_report)

    compare_parser = subparsers.add_parser(
        "compare",
        help=(
            "Offline cross-system comparison of already-collected evidence "
            "(for example a local MLX model against hosted API models). Reads "
            "`workloads run --output-dir` results directories; never loads a "
            "model, calls an API, or executes a benchmark. Systems are only "
            "compared within a comparable unit: identical workload, version, "
            "prompt hash, context tier, evaluator, output cap and sampling."
        ),
    )
    compare_parser.add_argument(
        "--results",
        nargs="+",
        required=True,
        help="One or more `workloads run --output-dir` results directories",
    )
    compare_parser.add_argument(
        "--policy",
        required=True,
        help=(
            "Path to a compare policy JSON/YAML file (one objective plus the "
            "constraints a system must clear before it is ranked)"
        ),
    )
    compare_parser.add_argument(
        "--pricing",
        default=None,
        help=(
            "Path to a versioned pricing manifest JSON/YAML file. Required for "
            "any cost objective. Without it the report contains no monetary "
            "values at all rather than guessed ones."
        ),
    )
    compare_parser.add_argument(
        "--tune-report",
        nargs="+",
        default=None,
        help=(
            "Optional paths to `tune --output` reports to record as "
            "corroborating evidence in the report's provenance. They are "
            "recorded, never merged into the comparison."
        ),
    )
    compare_parser.add_argument(
        "--output",
        default=None,
        help="Atomically write the full compare report JSON to this path",
    )
    compare_parser.add_argument(
        "--explain",
        action="store_true",
        help=(
            "Print every ranked system, every dominated frontier entry and "
            "every rejection reason (default: a concise summary)"
        ),
    )
    compare_parser.set_defaults(func=_cmd_compare)

    compare_ab_parser = subparsers.add_parser(
        "compare-ab",
        help=(
            "Paired A/B verdict between two sets of `workloads run` results "
            "directories. Pairs runs by workload, version, prompt hash and "
            "context tier, checks that only the declared settings differ "
            "between the sides, then gives a sign-test verdict per metric "
            "(pass rate, total latency, time to first token, and with "
            "--speculative time per output token and draft acceptance, and "
            "with --kv-cache first-sight and repeat runs apart). Exit 0 when "
            "the pre-check is clean, 2 when it is not, 1 on bad input."
        ),
    )
    compare_ab_parser.add_argument(
        "--a",
        nargs="+",
        required=True,
        metavar="DIR",
        help="Results directories for side A (the baseline)",
    )
    compare_ab_parser.add_argument(
        "--b",
        nargs="+",
        required=True,
        metavar="DIR",
        help="Results directories for side B (the change)",
    )
    compare_ab_parser.add_argument(
        "--vary",
        nargs="+",
        default=None,
        metavar="NAME",
        help=(
            "Settings the experiment changes on purpose, as a named field "
            "(model_id, temperature, quantization, ...), config.<path> into "
            "the recorded command.config, or engine.<setting> for a server "
            "setting run-api recorded with --engine-probe or --engine-config "
            "(engine alone names them all). Each must differ in every pair. "
            "Omit to check that nothing differs (an A/A drift check)."
        ),
    )
    compare_ab_parser.add_argument(
        "--accept-difference",
        nargs="+",
        default=None,
        metavar="NAME",
        help=(
            "Settings allowed to differ without being part of the "
            "experiment, such as runtime_version. Accept "
            "execution_config_hash to rely on the named fields when older "
            "runs carry no command.config, and engine_capture to compare "
            "runs whose engine settings were captured beside ones that were "
            "not."
        ),
    )
    compare_ab_parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help=(
            "Family-wise significance level, split evenly across the "
            "metrics that have data, the logprob test when both sides "
            "requested logprobs, the two --speculative tests and the three "
            "--kv-cache tests when given (default: 0.05)"
        ),
    )
    compare_ab_parser.add_argument(
        "--speculative",
        action="store_true",
        help=(
            "Also test draft acceptance against decode speed on the same "
            "runs: time per output token as a B/A median ratio and the draft "
            "acceptance rate as a B minus A difference, then flag a side "
            "that accepts more drafts without decoding faster. Adds two "
            "tests to the Bonferroni family; the exit code is unchanged."
        ),
    )
    compare_ab_parser.add_argument(
        "--min-speedup",
        type=float,
        default=None,
        metavar="FRACTION",
        help=(
            "With --speculative, the per-token speedup the side that accepts "
            "more drafts should show: the flag reads acceptance_without_speedup "
            "only when the interval rules out a speedup this large (default: "
            "0.05, between 0 and 1)"
        ),
    )
    compare_ab_parser.add_argument(
        "--kv-cache",
        action="store_true",
        help=(
            "Also split each unit's runs per side by start time into its "
            "first sight and its repeats, and test time to first token on "
            "each and the cached share of the prompt on the repeats. Reset "
            "the cache before each side and run each side as one block, or "
            "first sight is not a cold cache. Adds three tests to the "
            "Bonferroni family; the exit code is unchanged."
        ),
    )
    compare_ab_parser.add_argument(
        "--output",
        default=None,
        help="Atomically write the full compare-ab report JSON to this path",
    )
    compare_ab_parser.add_argument(
        "--explain",
        action="store_true",
        help=(
            "Also list every differing field with the values each side "
            "recorded, the runs each metric used, and every run left out of "
            "either side and why"
        ),
    )
    compare_ab_parser.set_defaults(func=_cmd_compare_ab)

    compare_report_parser = subparsers.add_parser(
        "compare-report",
        help=(
            "Render a `compare` JSON report as a single, self-contained, "
            "portable HTML file (inline CSS, no JavaScript, no CDN, works "
            "offline). Never re-scores or re-computes anything."
        ),
    )
    compare_report_parser.add_argument(
        "--input",
        required=True,
        help="Path to a `compare --output` JSON report",
    )
    compare_report_parser.add_argument(
        "--output",
        required=True,
        help="Path to atomically write the rendered HTML report to",
    )
    compare_report_parser.add_argument(
        "--include-paths",
        action="store_true",
        help=(
            "Include full local artifact paths as plain text. Default: redact "
            "every path to a basename/stable `runs/<run_id>/<file>` label so "
            "the report is safe to share."
        ),
    )
    compare_report_parser.set_defaults(func=_cmd_compare_report)

    optimize_parser = subparsers.add_parser(
        "optimize",
        help=(
            "End-to-end: execute selected `workloads generate-matrix` rows, "
            "offline-tune the resulting evidence, and render the JSON/HTML "
            "report in one invocation. Composes `workloads run`, `tune`, "
            "and `tune-report` exactly as they already behave; never loads "
            "a model, downloads weights, or writes a report until its own "
            "phase's evidence exists and validates."
        ),
    )
    optimize_parser.add_argument(
        "--matrix",
        required=True,
        help="Path to a `workloads generate-matrix` manifest.json",
    )
    optimize_parser.add_argument(
        "--model-path",
        default=None,
        help=(
            "Existing local target MLX model directory; required unless "
            "--dry-run (models are never downloaded)"
        ),
    )
    optimize_parser.add_argument(
        "--draft-model-path",
        default=None,
        help=(
            "Optional existing local MLX draft model; enables generic "
            "draft-model speculation on selected autoregressive rows, "
            "never on native-mtp rows"
        ),
    )
    optimize_parser.add_argument("--num-draft-tokens", type=int, default=2)
    optimize_parser.add_argument(
        "--results",
        required=True,
        help=(
            "The `workloads run` results directory for this invocation; "
            "this is also the only results directory tuned unless "
            "--extra-results explicitly opts in additional ones"
        ),
    )
    optimize_parser.add_argument(
        "--extra-results",
        nargs="+",
        default=None,
        help=(
            "Opt-in: additional already-collected `workloads run` results "
            "directories to include when tuning, alongside --results. "
            "Omit to tune only the evidence produced by this invocation"
        ),
    )
    optimize_parser.add_argument(
        "--run-id", nargs="+", default=None, help="Select specific run_id(s)"
    )
    optimize_parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        choices=[category.value for category in WorkloadCategory],
        help="Filter selected rows by workload category",
    )
    optimize_parser.add_argument(
        "--context-tier",
        nargs="+",
        default=None,
        choices=[tier.value for tier in ContextTier],
        help="Filter selected rows by context tier",
    )
    optimize_parser.add_argument(
        "--mode",
        nargs="+",
        default=None,
        choices=[DECODE_MODE_AUTOREGRESSIVE, DECODE_MODE_NATIVE_MTP],
        help=(
            "Filter selected rows by decode mode; native-mtp rows are "
            "always rejected as unsupported, never executed"
        ),
    )
    optimize_parser.add_argument("--seed", type=int, default=0)
    optimize_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run all selected rows even if a hash-matching completed artifact exists",
    )
    optimize_parser.add_argument(
        "--policy",
        required=True,
        help="Path to a tune policy JSON/YAML file (objective + constraints)",
    )
    optimize_parser.add_argument(
        "--report-json",
        default=None,
        help=(
            "Atomically write the full tune report JSON to this path; "
            "required unless --dry-run"
        ),
    )
    optimize_parser.add_argument(
        "--report-html",
        default=None,
        help=(
            "Atomically write a self-contained HTML tune report to this "
            "path. Optional: omit to skip HTML rendering entirely"
        ),
    )
    optimize_parser.add_argument(
        "--include-paths",
        action="store_true",
        help=(
            "Include full local artifact paths in the HTML report. "
            "Default: redact every path, same as `tune-report`"
        ),
    )
    optimize_parser.add_argument(
        "--summary-json",
        default=None,
        help=(
            "Path to atomically write the machine-readable orchestration "
            "summary (phase statuses, run counts, recommendations, exit "
            "status) to. Default: <--results>/optimize_summary.json"
        ),
    )
    optimize_parser.add_argument(
        "--explain",
        action="store_true",
        help=(
            "Print every violated constraint for every rejected candidate "
            "(same as `tune --explain`)"
        ),
    )
    optimize_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Print selected rows, required local model paths, expected "
            "run/tune/report artifacts, unsupported rows, and blockers "
            "without loading any model, tuning, or writing any report"
        ),
    )
    optimize_parser.set_defaults(func=_cmd_optimize)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # The scope, rather than a bare assignment, so the state is undone on
    # every exit path including the ``SystemExit`` argparse raises. Left
    # standing it would suppress installation for the next parse in this
    # process, which would then be scrubbed against the wrong argv.
    #
    # The command runs inside the scope too. ``_api_detail`` scrubs argv
    # values out of its diagnostics, and a value the caller supplied can
    # surface long after parsing succeeds: a path that does not open
    # reaches the error text verbatim. Closing the scope at the end of
    # parsing left that scrub with nothing installed and made it a no-op
    # for exactly the values it exists to remove.
    with _argument_scrub_scope(parser, raw_argv):
        _reject_credential_arguments(raw_argv)
        args = parser.parse_args(raw_argv)
        args._invocation = (parser.prog, *raw_argv)
        status = args.func(args)
    sys.exit(status)


if __name__ == "__main__":
    main()
