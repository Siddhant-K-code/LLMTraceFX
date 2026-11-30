"""Import benchmark results saved by other tools.

``import_benchmark_file`` reads a ``vllm bench serve --save-result`` JSON file,
an AIPerf ``profile_export_aiperf.json`` file, one benchmark from a GuideLLM
``benchmarks.json`` report, one run from a SGLang ``bench_serving`` JSONL
file, a ``trtllm-bench --report_json`` file or one test from a llama.cpp
``llama-bench -o json`` or ``-o jsonl`` file and returns an
:class:`ImportedBenchmark`.
``import_aiperf_records_file`` reads AIPerf's per-request
``profile_export.jsonl`` with its summary and computes the statistics itself.
``import_engine_otlp_file`` reads the request spans an inference engine
wrote to its own OTLP/JSON trace and computes the statistics itself.
Each one runs the whole-run conformance rules (``conformance``) and records
the outcome in the artifact.
The perf gate accepts the written artifact. Only the standard library is
imported here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .._artifact_io import (
    MAX_EVIDENCE_ARTIFACT_BYTES,
    ArtifactReadError,
    read_bounded_regular_bytes,
)
from .aiperf import import_aiperf, looks_like_aiperf_profile
from .aiperf_records import import_aiperf_records, looks_like_aiperf_records
from .artifact import (
    AIPERF_RECORDS_TOOL,
    AIPERF_TOOL,
    DERIVED,
    ENGINE_OTLP_TOOLS,
    GUIDELLM_TOOL,
    IMPORTED_BENCHMARK_KIND,
    IMPORTED_DERIVED,
    IMPORTED_REPORTED,
    LLAMA_BENCH_TOOL,
    MAX_IMPORTED_ARTIFACT_BYTES,
    MEASURED_NATIVE,
    METRIC_DIRECTIONS,
    SERVER_REPORTED,
    SGLANG_BENCH_TOOL,
    SGLANG_OTLP_TOOL,
    SUPPORTED_TOOLS,
    TRTLLM_BENCH_TOOL,
    TRTLLM_OTLP_TOOL,
    VLLM_BENCH_TOOL,
    VLLM_OTLP_TOOL,
    BenchmarkImportError,
    ImportedArtifactError,
    ImportedBenchmark,
    ImportedInterval,
    ImportedMetric,
    ImportedSource,
    ImportedSpeculative,
    ImportedTotal,
    ImportedValue,
    is_imported_benchmark,
    parse_json_document,
    read_imported_benchmark,
)
from .conformance import with_conformance
from .engine_otlp import ENGINE_LAYOUTS, import_engine_otlp, looks_like_otlp_traces
from .guidellm import import_guidellm, looks_like_guidellm_report
from .llama_bench import import_llama_bench, looks_like_llama_bench
from .sglang_bench import import_sglang_bench, looks_like_sglang_bench
from .trtllm_bench import import_trtllm_bench, looks_like_trtllm_bench
from .vllm_bench import import_vllm_bench, looks_like_vllm_bench

__all__ = [
    "AIPERF_RECORDS_TOOL",
    "AIPERF_TOOL",
    "DERIVED",
    "ENGINE_OTLP_TOOLS",
    "GUIDELLM_TOOL",
    "IMPORTED_BENCHMARK_KIND",
    "IMPORTED_DERIVED",
    "IMPORTED_REPORTED",
    "LLAMA_BENCH_TOOL",
    "MAX_IMPORTED_ARTIFACT_BYTES",
    "MEASURED_NATIVE",
    "METRIC_DIRECTIONS",
    "SERVER_REPORTED",
    "SGLANG_BENCH_TOOL",
    "SUPPORTED_TOOLS",
    "TRTLLM_BENCH_TOOL",
    "VLLM_BENCH_TOOL",
    "SGLANG_OTLP_TOOL",
    "TRTLLM_OTLP_TOOL",
    "VLLM_OTLP_TOOL",
    "BenchmarkImportError",
    "ImportedArtifactError",
    "ImportedBenchmark",
    "ImportedInterval",
    "ImportedMetric",
    "ImportedSource",
    "ImportedSpeculative",
    "ImportedTotal",
    "ImportedValue",
    "import_aiperf_records_file",
    "import_benchmark_file",
    "import_engine_otlp_file",
    "importer_version",
    "is_imported_benchmark",
    "read_imported_benchmark",
]

_TOOL_LABELS = {
    VLLM_BENCH_TOOL: "a `vllm bench serve --save-result` file",
    AIPERF_TOOL: "an AIPerf profile_export_aiperf.json file",
    GUIDELLM_TOOL: "a GuideLLM benchmarks.json report",
    SGLANG_BENCH_TOOL: "a SGLang bench_serving --output-file JSONL file",
    TRTLLM_BENCH_TOOL: "a trtllm-bench --report_json file",
    LLAMA_BENCH_TOOL: "a llama-bench -o json or -o jsonl file",
}
_COMMANDS = {
    VLLM_BENCH_TOOL: "vllm-bench",
    AIPERF_TOOL: "aiperf",
    GUIDELLM_TOOL: "guidellm",
    SGLANG_BENCH_TOOL: "sglang-bench",
    TRTLLM_BENCH_TOOL: "trtllm-bench",
    LLAMA_BENCH_TOOL: "llama-bench",
    VLLM_OTLP_TOOL: "vllm-otlp",
    SGLANG_OTLP_TOOL: "sglang-otlp",
    TRTLLM_OTLP_TOOL: "trtllm-otlp",
}
_SELECTABLE = (GUIDELLM_TOOL, SGLANG_BENCH_TOOL, LLAMA_BENCH_TOOL)
# Tools whose files are read as text: JSONL, or JSON written by llama-bench.
_TEXT_TOOLS = (SGLANG_BENCH_TOOL, LLAMA_BENCH_TOOL)


def importer_version() -> str | None:
    try:
        return version("llmtracefx")
    except PackageNotFoundError:
        return None  # Running from a source tree, as the GitHub Action does.


def _detected_tool(data: object) -> str | None:
    if is_imported_benchmark(data):
        return "llmtracefx"
    if looks_like_vllm_bench(data):
        return VLLM_BENCH_TOOL
    if looks_like_aiperf_profile(data):
        return AIPERF_TOOL
    if looks_like_guidellm_report(data):
        return GUIDELLM_TOOL
    if looks_like_trtllm_bench(data):
        return TRTLLM_BENCH_TOOL
    return None


def _read_source(path: Path) -> tuple[bytes, str]:
    try:
        raw = read_bounded_regular_bytes(path, MAX_EVIDENCE_ARTIFACT_BYTES)
    except (OSError, ArtifactReadError) as exc:
        raise BenchmarkImportError(f"{path}: {exc}") from exc
    try:
        return raw, raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BenchmarkImportError(f"{path} is not UTF-8 text: {exc}") from exc


def _records_hint(path: Path) -> str:
    return (
        f"{path} holds AIPerf per-request records (profile_export.jsonl); pass "
        f"it with `import aiperf <profile_export_aiperf.json> --records {path}`"
    )


def import_benchmark_file(
    path: str | Path,
    tool: str,
    *,
    benchmark: int | None = None,
    concurrency: int | None = None,
) -> ImportedBenchmark:
    """Read one source file written by ``tool`` and map it.

    ``benchmark`` picks one benchmark from a GuideLLM report, one run from
    a SGLang JSONL file or one test from a llama-bench file that holds
    several; other tools write one run per file and refuse it. ``concurrency`` declares the ``--concurrency`` a
    trtllm-bench run used, which its report does not record.

    Raises :class:`BenchmarkImportError` when the file is unreadable,
    malformed, from another tool, of an unsupported schema, or mixes runs.
    """
    return with_conformance(
        _import_benchmark_file(
            Path(path), tool, benchmark=benchmark, concurrency=concurrency
        )
    )


def _import_benchmark_file(
    path: Path, tool: str, *, benchmark: int | None, concurrency: int | None
) -> ImportedBenchmark:
    if tool not in _COMMANDS:
        raise BenchmarkImportError(f"unsupported tool {tool!r}")
    if benchmark is not None and tool not in _SELECTABLE:
        raise BenchmarkImportError(
            "--benchmark applies only to GuideLLM reports, SGLang "
            "bench_serving files and llama-bench files"
        )
    if concurrency is not None and tool != TRTLLM_BENCH_TOOL:
        raise BenchmarkImportError("--concurrency applies only to trtllm-bench")
    raw, text = _read_source(path)
    if looks_like_aiperf_records(text):
        raise BenchmarkImportError(_records_hint(path))
    if looks_like_otlp_traces(text):
        raise BenchmarkImportError(
            f"{path} holds OTLP trace data; import an engine's request spans "
            f"with `import {' or '.join(_COMMANDS[t] for t in ENGINE_OTLP_TOOLS)}`"
        )
    data: object = None
    if looks_like_sglang_bench(text):
        detected: str | None = SGLANG_BENCH_TOOL
    elif looks_like_llama_bench(text):
        detected = LLAMA_BENCH_TOOL
    elif tool in _TEXT_TOOLS:
        try:
            detected = _detected_tool(parse_json_document(text, str(path)))
        except BenchmarkImportError:
            detected = None  # Let the tool's parser report the error.
    else:
        data = parse_json_document(text, str(path))
        detected = _detected_tool(data)
    if detected == "llmtracefx":
        raise BenchmarkImportError(
            f"{path} is already an LLMTraceFX imported benchmark artifact"
        )
    if detected is not None and detected != tool:
        raise BenchmarkImportError(
            f"{path} looks like {_TOOL_LABELS[detected]}, not "
            f"{_TOOL_LABELS[tool]}; use `import {detected_command(detected)}`"
        )
    sha256 = hashlib.sha256(raw).hexdigest()
    version_ = importer_version()
    try:
        if tool == SGLANG_BENCH_TOOL:
            return import_sglang_bench(
                text,
                sha256=sha256,
                filename=path.name,
                importer_version=version_,
                run=benchmark,
            )
        if tool == LLAMA_BENCH_TOOL:
            return import_llama_bench(
                text,
                sha256=sha256,
                filename=path.name,
                importer_version=version_,
                test=benchmark,
            )
        if tool == TRTLLM_BENCH_TOOL:
            return import_trtllm_bench(
                data,
                sha256=sha256,
                filename=path.name,
                importer_version=version_,
                concurrency=concurrency,
            )
        if tool == GUIDELLM_TOOL:
            return import_guidellm(
                data,
                sha256=sha256,
                filename=path.name,
                importer_version=version_,
                benchmark=benchmark,
            )
        importer = import_vllm_bench if tool == VLLM_BENCH_TOOL else import_aiperf
        return importer(
            data, sha256=sha256, filename=path.name, importer_version=version_
        )
    except BenchmarkImportError as exc:
        raise BenchmarkImportError(f"{path}: {exc}") from exc


def import_aiperf_records_file(
    summary_path: str | Path,
    records_path: str | Path,
    *,
    slo: Mapping[str, float] | None = None,
) -> ImportedBenchmark:
    """Read AIPerf's ``profile_export.jsonl`` with the summary from the same run.

    The summary supplies the model, endpoint, load and AIPerf version and is
    checked as ``import_benchmark_file`` checks it. Raises
    :class:`BenchmarkImportError` when either file is refused or the two
    files disagree on request counts or token totals.
    """
    summary_path, records_path = Path(summary_path), Path(records_path)
    if summary_path.resolve() == records_path.resolve():
        raise BenchmarkImportError(
            "--records must be a different file from the summary"
        )
    summary = import_benchmark_file(summary_path, AIPERF_TOOL)
    raw, text = _read_source(records_path)
    if not looks_like_aiperf_records(text):
        try:
            data = parse_json_document(text, str(records_path))
        except BenchmarkImportError:
            data = None
        if looks_like_aiperf_profile(data):
            raise BenchmarkImportError(
                f"{records_path} is an AIPerf summary (profile_export_aiperf.json), "
                "not the per-request profile_export.jsonl"
            )
    try:
        return import_aiperf_records(
            text,
            summary=summary,
            sha256=hashlib.sha256(raw).hexdigest(),
            filename=records_path.name,
            slo=slo,
            importer_version=importer_version(),
        )
    except BenchmarkImportError as exc:
        raise BenchmarkImportError(f"{records_path}: {exc}") from exc


def import_engine_otlp_file(
    path: str | Path,
    tool: str,
    *,
    model: str | None = None,
    first_token_timed: bool = False,
) -> ImportedBenchmark:
    """Read an engine's OTLP/JSON trace file and map its request spans.

    ``model`` names the served model when the engine's spans do not.
    ``first_token_timed`` confirms how the run timed the first token, for
    engines whose spans do not show it (``sglang-otlp``).
    Raises :class:`BenchmarkImportError` when the file is unreadable, is not
    OTLP/JSON trace data, holds no request span of the engine, or repeats a
    span.
    """
    if tool not in ENGINE_OTLP_TOOLS:
        raise BenchmarkImportError(f"unsupported engine trace tool {tool!r}")
    path = Path(path)
    raw, text = _read_source(path)
    try:
        imported = import_engine_otlp(
            text,
            layout=ENGINE_LAYOUTS[tool],
            sha256=hashlib.sha256(raw).hexdigest(),
            filename=path.name,
            model=model,
            importer_version=importer_version(),
            first_token_timed=first_token_timed,
        )
    except BenchmarkImportError as exc:
        raise BenchmarkImportError(f"{path}: {exc}") from exc
    return with_conformance(imported)


def detected_command(tool: str) -> str:
    return _COMMANDS[tool]
