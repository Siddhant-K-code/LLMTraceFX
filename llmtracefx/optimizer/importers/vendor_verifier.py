"""Import the results of a model vendor's own provider verifier.

Model vendors publish verifiers that send a fixed request set to a provider
and score the answers. LLMTraceFX did not send those requests, so an import
is kept apart from its own measurements: the artifact kind is
``llmtracefx.imported_provider_check``, ``gate`` refuses it, and
``verify-provider report --imported`` prints it beside a report without
pairing it with the report's rows, testing it, or letting it change a
verdict or the exit code.

``k2-vendor-verifier`` reads the files MoonshotAI's K2-Vendor-Verifier
(K2VV) ``tool_calls_eval.py`` writes, from its first version (commit
``6c803a0``) to the latest change at the time of writing (``8f2ec3b``, still
current at ``0bc5061``): ``results.jsonl`` with one record per request and,
optionally, ``summary.json``. Records and summaries with keys outside those
versions are refused rather than guessed at.

LLMTraceFX recounts everything from the records, so counts and rates are
``derived``; the per-request ``status``, ``finish_reason`` and
``tool_calls_valid`` they are counted from are K2VV's
(``imported_reported``). The counts follow K2VV's ``compute_summary``. Each
record's ``hash`` must be the md5 K2VV takes of its request, and its
``finish_reason`` the one K2VV reads from its response, so an edited record
is refused. K2VV rewrites the results sorted by ``data_index`` with one
record per index when a run finishes, so a file that is not is refused as
unfinished. With ``--summary`` every count must match too; that is the only
check that no request is missing, and the artifact says whether it ran.

``--reference`` takes the results of a second run, usually the vendor's own
API, and computes K2VV's tool-call trigger similarity from its README:
rows are paired by ``data_index`` and must have sent the same request apart
from the settings K2VV overrides. A pair counts as a true positive when
both runs finished with ``tool_calls``, a false positive when only the
provider did, a false negative when only the reference did, and a true
negative otherwise. A pair where either run has no finish reason (a failed
request) is left out and counted, so a provider that fails the requests it
would answer differently cannot hide it.

Only the standard library is imported here.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .._artifact_io import (
    ArtifactReadError,
    read_bounded_regular_bytes,
    read_bounded_regular_text,
)
from .artifact import (
    DERIVED,
    IMPORTED_REPORTED,
    BenchmarkImportError,
    ImportedArtifactError,
    parse_json_document,
)

IMPORTED_PROVIDER_CHECK_KIND = "llmtracefx.imported_provider_check"
IMPORTED_PROVIDER_CHECK_SCHEMA_VERSION = "1"
K2VV_TOOL = "k2-vendor-verifier"
K2VV_VERSIONS = "tool_calls_eval.py 6c803a0 to 8f2ec3b"
MAX_RESULTS_BYTES = 256 * 1024 * 1024
MAX_SUMMARY_BYTES = 1024 * 1024
MAX_CHECK_ARTIFACT_BYTES = 1024 * 1024
CAVEAT = (
    "Imported from a vendor verifier run that LLMTraceFX did not send or "
    "grade: counts are recomputed from its records, but each answer's grade "
    "is the verifier's. Not paired with, tested against or gated on "
    "LLMTraceFX measurements."
)

ENDPOINTS = ("chat_completions", "completions")
COMPLETENESS_CHECKED = "checked_against_summary"
COMPLETENESS_NOT_CHECKED = "not_checked"
_COMPLETENESS = {
    COMPLETENESS_CHECKED: (
        "every count in summary.json matches the records, so no request is " "missing"
    ),
    COMPLETENESS_NOT_CHECKED: (
        "no summary.json was given, so a request the run never wrote is not " "noticed"
    ),
}
SOURCE_ROLES = ("results", "summary", "reference_results")

COUNT_NAMES = (
    "requests",
    "success_count",
    "failure_count",
    "finish_stop",
    "finish_tool_calls",
    "finish_others",
    "successful_tool_call_count",
    "schema_validation_error_count",
)
CONFUSION_NAMES = ("tp", "fp", "fn", "tn")
SCHEMA_ACCURACY = "schema_accuracy"
SCHEMA_ACCURACY_DEFINITION = "successful_tool_call_count / finish_tool_calls"
REFERENCE_METRICS = {
    "tool_call_precision": "tp / (tp + fp)",
    "tool_call_recall": "tp / (tp + fn)",
    "tool_call_f1": (
        "2 tp / (2 tp + fp + fn), the harmonic mean of precision and recall "
        "wherever that is defined"
    ),
}
_LABEL = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TOLERANCE = 1e-9

_RECORD_KEYS = frozenset(
    {
        "data_index",
        "request",
        "response",
        "status",
        "finish_reason",
        "tool_calls_valid",
        "last_run_at",
        "duration_ms",
        "hash",
    }
)
# 8f2ec3b added extra_body.
_OPTIONAL_RECORD_KEYS = frozenset({"extra_body"})
_SUMMARY_KEYS = frozenset(
    {
        "model",
        "success_count",
        "failure_count",
        "finish_stop",
        "finish_tool_calls",
        "finish_others",
        "finish_others_detail",
        "schema_validation_error_count",
        "successful_tool_call_count",
    }
)
# b046c2c added these together.
_SUMMARY_RUN_KEYS = frozenset(
    {"usage", "eval_started_at", "eval_finished_at", "eval_duration_ms"}
)
_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
# Settings K2VV overrides or adds per run, left out when pairing requests.
_RUN_SETTINGS = frozenset({"model", "temperature", "max_tokens", "stream_options"})
# Keys only MiniMax-Provider-Verifier writes.
_MINIMAX_KEYS = frozenset(
    {"expected_tool_call", "tool_calls_finish_tool_calls", "all_count"}
)


@dataclass(frozen=True)
class SourceFile:
    role: str
    filename: str
    sha256: str
    bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "filename": self.filename,
            "sha256": self.sha256,
            "bytes": self.bytes,
        }


@dataclass(frozen=True)
class ReferenceComparison:
    """K2VV's tool-call trigger similarity against a reference run."""

    model: str
    rows: int
    paired_rows: int
    results_only: int
    reference_only: int
    no_finish_reason_results: int
    no_finish_reason_reference: int
    no_finish_reason_both: int
    confusion: Mapping[str, int]

    @property
    def compared_pairs(self) -> int:
        return sum(self.confusion.values())

    @property
    def metrics(self) -> dict[str, float | None]:
        tp, fp, fn = (self.confusion[name] for name in ("tp", "fp", "fn"))
        return {
            "tool_call_precision": _ratio(tp, tp + fp),
            "tool_call_recall": _ratio(tp, tp + fn),
            "tool_call_f1": _ratio(2 * tp, 2 * tp + fp + fn),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "provenance": DERIVED,
            "rows": self.rows,
            "paired_rows": self.paired_rows,
            "unpaired": {
                "results_only": self.results_only,
                "reference_only": self.reference_only,
            },
            "no_finish_reason": {
                "results": self.no_finish_reason_results,
                "reference": self.no_finish_reason_reference,
                "both": self.no_finish_reason_both,
            },
            "compared_pairs": self.compared_pairs,
            "confusion": {
                name: _count(self.confusion[name]) for name in CONFUSION_NAMES
            },
            "metrics": {
                name: {
                    "value": value,
                    "unit": "ratio",
                    "provenance": DERIVED,
                    "definition": REFERENCE_METRICS[name],
                }
                for name, value in self.metrics.items()
            },
        }


@dataclass(frozen=True)
class ImportedProviderCheck:
    provider: str
    model: str
    sources: tuple[SourceFile, ...]
    endpoint: str
    temperature: float | None
    max_tokens: int | None
    completeness: str
    counts: Mapping[str, int]
    finish_others_detail: Mapping[str, int]
    reference: ReferenceComparison | None = None
    importer_version: str | None = None
    tool: str = K2VV_TOOL
    notes: tuple[str, ...] = field(default=())

    @property
    def schema_accuracy(self) -> float | None:
        return _ratio(
            self.counts["successful_tool_call_count"],
            self.counts["finish_tool_calls"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": IMPORTED_PROVIDER_CHECK_KIND,
            "schema_version": IMPORTED_PROVIDER_CHECK_SCHEMA_VERSION,
            "importer": {"name": "llmtracefx", "version": self.importer_version},
            "caveat": CAVEAT,
            "source": {
                "tool": self.tool,
                "versions": K2VV_VERSIONS,
                "files": [source.to_dict() for source in self.sources],
            },
            "provider": self.provider,
            "model": self.model,
            "request_settings": {
                "endpoint": self.endpoint,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            "completeness": {
                "status": self.completeness,
                "detail": _COMPLETENESS[self.completeness],
            },
            "sample_provenance": IMPORTED_REPORTED,
            "counts": {name: _count(self.counts[name]) for name in COUNT_NAMES},
            "finish_others_detail": dict(sorted(self.finish_others_detail.items())),
            "metrics": {
                SCHEMA_ACCURACY: {
                    "value": self.schema_accuracy,
                    "unit": "ratio",
                    "provenance": DERIVED,
                    "definition": SCHEMA_ACCURACY_DEFINITION,
                }
            },
            "reference": None if self.reference is None else self.reference.to_dict(),
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"


def _count(value: int) -> dict[str, Any]:
    return {"value": value, "unit": "count", "provenance": DERIVED}


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


@dataclass(frozen=True)
class _Row:
    index: int
    status: str
    finish_reason: str | None
    tool_calls_valid: bool | None
    input_digest: str


@dataclass(frozen=True)
class _Run:
    source: SourceFile
    model: str
    endpoint: str
    temperature: float | None
    max_tokens: int | None
    rows: tuple[_Row, ...]
    usage: Mapping[str, int]

    def counts(self) -> tuple[dict[str, int], dict[str, int]]:
        """``compute_summary`` in tool_calls_eval.py, plus the request total."""
        counts = dict.fromkeys(COUNT_NAMES, 0)
        others: dict[str, int] = {}
        counts["requests"] = len(self.rows)
        for row in self.rows:
            counts["success_count" if row.status == "success" else "failure_count"] += 1
            if row.finish_reason == "stop":
                counts["finish_stop"] += 1
            elif row.finish_reason == "tool_calls":
                counts["finish_tool_calls"] += 1
                if row.tool_calls_valid:
                    counts["successful_tool_call_count"] += 1
                else:
                    counts["schema_validation_error_count"] += 1
            elif row.finish_reason:
                counts["finish_others"] += 1
                others[row.finish_reason] = others.get(row.finish_reason, 0) + 1
        return counts, others


def import_k2_vendor_verifier(
    results: str | Path,
    *,
    provider: str,
    summary: str | Path | None = None,
    reference: str | Path | None = None,
    importer_version: str | None = None,
) -> ImportedProviderCheck:
    """Read a K2VV ``results.jsonl`` and, optionally, its summary and a reference.

    Raises :class:`BenchmarkImportError` when a file is unreadable, is not
    from a known K2VV version, was edited, comes from an unfinished run, or
    does not match the others.
    """
    if not isinstance(provider, str) or not _LABEL.fullmatch(provider):
        raise BenchmarkImportError(
            "--provider must be 1 to 64 lowercase letters, digits, '.', '_' or "
            "'-', starting with a letter or digit; K2VV does not record the "
            "provider, so this names it"
        )
    run = _read_run(Path(results), "results")
    sources = [run.source]
    counts, others = run.counts()
    completeness = COMPLETENESS_NOT_CHECKED
    notes: list[str] = []
    if summary is not None:
        sources.append(_check_summary(Path(summary), run, counts, others))
        completeness = COMPLETENESS_CHECKED
    comparison = None
    if reference is not None:
        reference_run = _read_run(Path(reference), "reference_results")
        if reference_run.source.sha256 == run.source.sha256:
            raise BenchmarkImportError(
                "--reference is the same file as the results; pass another run, "
                "usually the vendor's own API"
            )
        sources.append(reference_run.source)
        comparison = _compare(run, reference_run)
        if reference_run.model != run.model:
            notes.append(
                f"The reference run asked for model {reference_run.model!r} and "
                f"the results for {run.model!r}. Providers name models their "
                "own way, so this is not refused, but K2VV's similarity is "
                "meant for the same model on two providers."
            )
    return ImportedProviderCheck(
        provider=provider,
        model=run.model,
        sources=tuple(sources),
        endpoint=run.endpoint,
        temperature=run.temperature,
        max_tokens=run.max_tokens,
        completeness=completeness,
        counts=counts,
        finish_others_detail=others,
        reference=comparison,
        importer_version=importer_version,
        notes=tuple(notes),
    )


def _read(path: Path, limit: int) -> bytes:
    try:
        return read_bounded_regular_bytes(path, limit)
    except (OSError, ArtifactReadError) as exc:
        raise BenchmarkImportError(f"{path}: {exc}") from exc


def _source(path: Path, role: str, raw: bytes) -> SourceFile:
    return SourceFile(
        role=role,
        filename=path.name,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
    )


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate key {key[:80]!r}")
        data[key] = value
    return data


# K2VV writes with Python's json module, so NaN is accepted as it wrote it;
# only the fields read below are used, and they are checked.
_DECODER = json.JSONDecoder(object_pairs_hook=_no_duplicate_keys)


def _read_run(path: Path, role: str) -> _Run:
    raw = _read(path, MAX_RESULTS_BYTES)
    rows: list[_Row] = []
    models: set[str] = set()
    endpoints: set[str] = set()
    temperatures: set[float | None] = set()
    max_tokens: set[Any] = set()
    usage = dict.fromkeys(_USAGE_KEYS, 0)
    for number, line in enumerate(io.BytesIO(raw), 1):
        if not line.strip():
            continue
        where = f"{path} line {number}"
        try:
            record = _DECODER.decode(line.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise BenchmarkImportError(f"{where} is not UTF-8: {exc}") from exc
        except RecursionError as exc:
            raise BenchmarkImportError(f"{where} is nested too deeply") from exc
        except ValueError as exc:
            if number == 1:
                _refuse_other_file(path, raw)
            raise BenchmarkImportError(f"{where} is not a JSON object: {exc}") from exc
        if not isinstance(record, dict):
            raise BenchmarkImportError(f"{where} is not a JSON object")
        if number == 1:
            _refuse_other_record(path, record)
        row, request = _row(record, where)
        if rows and row.index <= rows[-1].index:
            raise BenchmarkImportError(
                f"{where}: data_index {row.index} follows {rows[-1].index}. "
                "K2VV rewrites results.jsonl sorted by data_index with one "
                "record per request when a run finishes, so this run did not "
                "finish or the file was edited; rerun K2VV with --incremental "
                "to finish it"
            )
        rows.append(row)
        model = request.get("model")
        if not isinstance(model, str) or not model:
            raise BenchmarkImportError(f"{where}: request.model is not a string")
        models.add(model)
        endpoints.add("completions" if "prompt" in request else "chat_completions")
        temperatures.add(_setting(request.get("temperature")))
        max_tokens.add(_setting(request.get("max_tokens")))
        response_usage = (
            record["response"].get("usage")
            if isinstance(record["response"], dict)
            else None
        )
        if isinstance(response_usage, dict):
            for key in _USAGE_KEYS:
                # compute_summary adds a value only when it is an int.
                value = response_usage.get(key)
                if isinstance(value, int):
                    usage[key] += value
    if not rows:
        raise BenchmarkImportError(f"{path} holds no K2VV records")
    if len(models) > 1:
        raise BenchmarkImportError(
            f"{path} mixes models {', '.join(sorted(models))}; one K2VV run "
            "sends every request to one --model, so import each run on its own"
        )
    if len(endpoints) > 1:
        raise BenchmarkImportError(
            f"{path} mixes chat requests and --use_raw_completions prompts; "
            "import each run on its own"
        )
    temperature = next(iter(temperatures)) if len(temperatures) == 1 else None
    tokens = next(iter(max_tokens)) if len(max_tokens) == 1 else None
    return _Run(
        source=_source(path, role, raw),
        model=models.pop(),
        endpoint=endpoints.pop(),
        temperature=None if temperature is None else float(temperature),
        max_tokens=tokens if isinstance(tokens, int) and tokens >= 0 else None,
        rows=tuple(rows),
        usage=usage,
    )


def _setting(value: Any) -> float | None:
    """A request setting if it is a finite number, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _row(record: dict[str, Any], where: str) -> tuple[_Row, dict[str, Any]]:
    keys = set(record)
    missing = sorted(_RECORD_KEYS - keys)
    unknown = sorted(keys - _RECORD_KEYS - _OPTIONAL_RECORD_KEYS)
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"lacks {', '.join(missing)}")
        if unknown:
            parts.append(f"has {', '.join(name[:40] for name in unknown[:5])}")
        raise BenchmarkImportError(
            f"{where} {' and '.join(parts)}, so it is not a record from a known "
            f"K2-Vendor-Verifier version ({K2VV_VERSIONS})"
        )
    index = record["data_index"]
    if isinstance(index, bool) or not isinstance(index, int) or index < 1:
        raise BenchmarkImportError(f"{where}: data_index is not a positive integer")
    request = record["request"]
    if not isinstance(request, dict):
        raise BenchmarkImportError(f"{where}: request is not an object")
    status = record["status"]
    if status not in ("success", "failed"):
        raise BenchmarkImportError(
            f"{where}: status {str(status)[:40]!r} is neither 'success' nor " "'failed'"
        )
    finish_reason = record["finish_reason"]
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise BenchmarkImportError(f"{where}: finish_reason is not a string")
    if finish_reason != _response_finish_reason(record["response"]):
        raise BenchmarkImportError(
            f"{where}: finish_reason does not match the response's first "
            "choice, which K2VV reads it from; the record was edited"
        )
    valid = record["tool_calls_valid"]
    if valid is not None and not isinstance(valid, bool):
        raise BenchmarkImportError(f"{where}: tool_calls_valid is not a boolean")
    if valid is not None and finish_reason != "tool_calls":
        raise BenchmarkImportError(
            f"{where}: tool_calls_valid is set but finish_reason is not "
            "'tool_calls'; K2VV validates only tool-call answers"
        )
    if not isinstance(record["hash"], str) or record["hash"] != _k2vv_hash(request):
        raise BenchmarkImportError(
            f"{where}: hash is not the md5 K2VV takes of the request; the "
            "request was edited after K2VV wrote it"
        )
    pairing = {key: value for key, value in request.items() if key not in _RUN_SETTINGS}
    digest = hashlib.sha256(_canonical(pairing).encode("utf-8")).hexdigest()
    return (
        _Row(
            index=index,
            status=status,
            finish_reason=finish_reason,
            tool_calls_valid=valid,
            input_digest=digest,
        ),
        request,
    )


def _canonical(value: Any) -> str:
    # compute_hash in tool_calls_eval.py serialises this way.
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _k2vv_hash(request: dict[str, Any]) -> str:
    return hashlib.md5(
        _canonical(request).encode("utf-8"), usedforsecurity=False
    ).hexdigest()


def _response_finish_reason(response: Any) -> Any:
    """The finish reason ``process_request`` reads, in every pinned version."""
    if not isinstance(response, dict):
        return None
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    return choice.get("finish_reason") if isinstance(choice, dict) else None


def _refuse_other_record(path: Path, record: Mapping[str, Any]) -> None:
    if _MINIMAX_KEYS & set(record):
        raise BenchmarkImportError(
            f"{path} looks like MiniMax-Provider-Verifier output, which this "
            "importer does not read yet; `import k2-vendor-verifier` reads "
            "K2-Vendor-Verifier results.jsonl"
        )
    if _SUMMARY_KEYS <= set(record):
        raise BenchmarkImportError(
            f"{path} is a K2-Vendor-Verifier summary.json; pass the "
            f"results.jsonl as the source and this file with --summary"
        )
    if record.get("kind") == IMPORTED_PROVIDER_CHECK_KIND:
        raise BenchmarkImportError(
            f"{path} is already an LLMTraceFX imported provider check"
        )


def _refuse_other_file(path: Path, raw: bytes) -> None:
    """Name a summary.json (K2VV indents it, so it is not one record per line)."""
    try:
        data = parse_json_document(raw.decode("utf-8"), str(path))
    except (UnicodeDecodeError, BenchmarkImportError):
        return
    if isinstance(data, dict):
        _refuse_other_record(path, data)


def _check_summary(
    path: Path, run: _Run, counts: Mapping[str, int], others: Mapping[str, int]
) -> SourceFile:
    raw = _read(path, MAX_SUMMARY_BYTES)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BenchmarkImportError(f"{path} is not UTF-8: {exc}") from exc
    data = parse_json_document(text, str(path), reject_duplicate_keys=True)
    if not isinstance(data, dict):
        raise BenchmarkImportError(f"{path} is not a JSON object")
    keys = set(data)
    if _MINIMAX_KEYS & keys:
        raise BenchmarkImportError(
            f"{path} looks like a MiniMax-Provider-Verifier summary, not a "
            "K2-Vendor-Verifier one"
        )
    if keys not in (_SUMMARY_KEYS, _SUMMARY_KEYS | _SUMMARY_RUN_KEYS):
        raise BenchmarkImportError(
            f"{path} does not hold the keys of a summary.json from a known "
            f"K2-Vendor-Verifier version ({K2VV_VERSIONS})"
        )
    if "eval_finished_at" in data and data["eval_finished_at"] is None:
        raise BenchmarkImportError(
            f"{path} has no eval_finished_at. K2VV writes summary.json when a "
            "run starts and again when it finishes, so this run did not "
            "finish; an --incremental rerun with nothing left to send also "
            "leaves the start-of-run summary. Import the results without "
            "--summary, or finish the run"
        )
    if data["model"] != run.model:
        raise BenchmarkImportError(
            f"{path} is for model {str(data['model'])[:80]!r} but the results "
            f"are for {run.model!r}"
        )
    expected: dict[str, Any] = {
        name: counts[name] for name in COUNT_NAMES if name != "requests"
    }
    expected["finish_others_detail"] = dict(others)
    if "usage" in data:
        expected["usage"] = dict(run.usage)
    for key, value in expected.items():
        if data[key] != value or type(data[key]) is not type(value):
            raise BenchmarkImportError(
                f"{path} says {key} is {json.dumps(data[key])[:120]} but the "
                f"results hold {json.dumps(value)[:120]}; the summary is from "
                "another run, or the results were cut short or edited"
            )
    return _source(path, "summary", raw)


def _compare(run: _Run, reference: _Run) -> ReferenceComparison:
    ours = {row.index: row for row in run.rows}
    theirs = {row.index: row for row in reference.rows}
    paired = sorted(ours.keys() & theirs.keys())
    if not paired:
        raise BenchmarkImportError(
            "the results and --reference share no data_index; run both from "
            "the same K2VV samples file"
        )
    confusion = dict.fromkeys(CONFUSION_NAMES, 0)
    missing = {"results": 0, "reference": 0, "both": 0}
    for index in paired:
        mine, other = ours[index], theirs[index]
        if mine.input_digest != other.input_digest:
            raise BenchmarkImportError(
                f"data_index {index} sent different messages, tools or prompt "
                "in the results and in --reference; pair runs of the same K2VV "
                "samples file, both through chat completions (a "
                "--use_raw_completions run sends a rendered prompt instead)"
            )
        if not mine.finish_reason or not other.finish_reason:
            side = (
                "both"
                if not mine.finish_reason and not other.finish_reason
                else ("results" if not mine.finish_reason else "reference")
            )
            missing[side] += 1
            continue
        called = mine.finish_reason == "tool_calls"
        expected = other.finish_reason == "tool_calls"
        name = ("tp" if expected else "fp") if called else ("fn" if expected else "tn")
        confusion[name] += 1
    return ReferenceComparison(
        model=reference.model,
        rows=len(reference.rows),
        paired_rows=len(paired),
        results_only=len(ours) - len(paired),
        reference_only=len(theirs) - len(paired),
        no_finish_reason_results=missing["results"],
        no_finish_reason_reference=missing["reference"],
        no_finish_reason_both=missing["both"],
        confusion=confusion,
    )


def is_imported_provider_check(data: Any) -> bool:
    return isinstance(data, dict) and data.get("kind") == IMPORTED_PROVIDER_CHECK_KIND


def read_imported_provider_check(path: str | Path) -> tuple[ImportedProviderCheck, str]:
    """Read and check an artifact; also return the sha256 of its bytes."""
    try:
        text = read_bounded_regular_text(path, MAX_CHECK_ARTIFACT_BYTES)
    except (OSError, ArtifactReadError) as exc:
        raise ImportedArtifactError(f"{path}: {exc}") from exc
    try:
        data = parse_json_document(text, str(path), reject_duplicate_keys=True)
    except BenchmarkImportError as exc:
        raise ImportedArtifactError(str(exc)) from exc
    try:
        check = parse_imported_provider_check(data)
    except ImportedArtifactError as exc:
        raise ImportedArtifactError(f"{path}: {exc}") from exc
    return check, hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fail(message: str) -> ImportedArtifactError:
    return ImportedArtifactError(message)


def _object(value: Any, name: str, keys: frozenset[str] | set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(f"{name} must be an object")
    if set(value) != set(keys):
        raise _fail(f"{name} must hold exactly {', '.join(sorted(keys))}")
    return value


def _int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _fail(f"{name} must be a non-negative integer")
    return value


def _labelled_count(value: Any, name: str) -> int:
    item = _object(value, name, {"value", "unit", "provenance"})
    if item["unit"] != "count" or item["provenance"] != DERIVED:
        raise _fail(f"{name} must be a derived count")
    return _int(item["value"], f"{name}.value")


def _check_ratio(
    value: Any, name: str, expected: float | None, definition: str
) -> None:
    item = _object(value, name, {"value", "unit", "provenance", "definition"})
    if (
        item["unit"] != "ratio"
        or item["provenance"] != DERIVED
        or item["definition"] != definition
    ):
        raise _fail(f"{name} must be a derived ratio defined as {definition}")
    actual = item["value"]
    if expected is None:
        if actual is not None:
            raise _fail(f"{name}.value must be null when its denominator is 0")
        return
    if (
        isinstance(actual, bool)
        or not isinstance(actual, (int, float))
        or not math.isclose(actual, expected, rel_tol=0, abs_tol=_TOLERANCE)
    ):
        raise _fail(f"{name}.value does not match its counts")


_TOP_KEYS = frozenset(
    {
        "kind",
        "schema_version",
        "importer",
        "caveat",
        "source",
        "provider",
        "model",
        "request_settings",
        "completeness",
        "sample_provenance",
        "counts",
        "finish_others_detail",
        "metrics",
        "reference",
        "notes",
    }
)


def parse_imported_provider_check(data: Any) -> ImportedProviderCheck:
    """Check an artifact's structure and that its numbers agree with each other."""
    root = _object(data, "artifact", _TOP_KEYS)
    if root["kind"] != IMPORTED_PROVIDER_CHECK_KIND:
        raise _fail(f"kind must be {IMPORTED_PROVIDER_CHECK_KIND}")
    if root["schema_version"] != IMPORTED_PROVIDER_CHECK_SCHEMA_VERSION:
        raise _fail(f"unsupported schema_version {str(root['schema_version'])[:20]!r}")
    importer = _object(root["importer"], "importer", {"name", "version"})
    if importer["name"] != "llmtracefx" or not (
        importer["version"] is None or isinstance(importer["version"], str)
    ):
        raise _fail("importer must name llmtracefx and a string or null version")
    if root["caveat"] != CAVEAT:
        raise _fail("caveat was changed")
    source = _object(root["source"], "source", {"tool", "versions", "files"})
    if source["tool"] != K2VV_TOOL or source["versions"] != K2VV_VERSIONS:
        raise _fail(f"source must be {K2VV_TOOL} {K2VV_VERSIONS}")
    files = source["files"]
    if not isinstance(files, list):
        raise _fail("source.files must be a list")
    sources = tuple(_source_file(item, n) for n, item in enumerate(files))
    roles = [item.role for item in sources]
    if len(set(roles)) != len(roles) or roles[:1] != ["results"]:
        raise _fail("source.files must start with the results, each role once")
    provider = root["provider"]
    if not isinstance(provider, str) or not _LABEL.fullmatch(provider):
        raise _fail("provider must be a lowercase label")
    model = root["model"]
    if not isinstance(model, str) or not model:
        raise _fail("model must be a non-empty string")
    settings = _object(
        root["request_settings"],
        "request_settings",
        {"endpoint", "temperature", "max_tokens"},
    )
    if settings["endpoint"] not in ENDPOINTS:
        raise _fail(f"request_settings.endpoint must be one of {', '.join(ENDPOINTS)}")
    temperature = settings["temperature"]
    if temperature is not None and _setting(temperature) is None:
        raise _fail("request_settings.temperature must be a finite number or null")
    max_tokens = settings["max_tokens"]
    if max_tokens is not None:
        max_tokens = _int(max_tokens, "request_settings.max_tokens")
    completeness = _object(root["completeness"], "completeness", {"status", "detail"})
    status = completeness["status"]
    if status not in _COMPLETENESS or completeness["detail"] != _COMPLETENESS[status]:
        raise _fail("completeness must be one of the importer's statuses")
    if (status == COMPLETENESS_CHECKED) != ("summary" in roles):
        raise _fail("completeness is checked exactly when a summary was read")
    if root["sample_provenance"] != IMPORTED_REPORTED:
        raise _fail(f"sample_provenance must be {IMPORTED_REPORTED}")
    raw_counts = _object(root["counts"], "counts", set(COUNT_NAMES))
    counts = {
        name: _labelled_count(raw_counts[name], f"counts.{name}")
        for name in COUNT_NAMES
    }
    detail = root["finish_others_detail"]
    if not isinstance(detail, dict) or not all(
        isinstance(key, str)
        and key
        and not isinstance(value, bool)
        and isinstance(value, int)
        and value > 0
        for key, value in detail.items()
    ):
        raise _fail("finish_others_detail must map finish reasons to positive counts")
    if (
        counts["success_count"] + counts["failure_count"] != counts["requests"]
        or counts["successful_tool_call_count"]
        + counts["schema_validation_error_count"]
        != counts["finish_tool_calls"]
        or sum(detail.values()) != counts["finish_others"]
        or counts["finish_stop"] + counts["finish_tool_calls"] + counts["finish_others"]
        > counts["requests"]
        or {"stop", "tool_calls"} & set(detail)
    ):
        raise _fail("counts do not add up")
    check = ImportedProviderCheck(
        provider=provider,
        model=model,
        sources=sources,
        endpoint=settings["endpoint"],
        temperature=None if temperature is None else float(temperature),
        max_tokens=max_tokens,
        completeness=status,
        counts=counts,
        finish_others_detail=dict(detail),
        reference=None,
        importer_version=importer["version"],
    )
    metrics = _object(root["metrics"], "metrics", {SCHEMA_ACCURACY})
    _check_ratio(
        metrics[SCHEMA_ACCURACY],
        f"metrics.{SCHEMA_ACCURACY}",
        check.schema_accuracy,
        SCHEMA_ACCURACY_DEFINITION,
    )
    notes = root["notes"]
    if not isinstance(notes, list) or not all(isinstance(n, str) for n in notes):
        raise _fail("notes must be a list of strings")
    reference = root["reference"]
    if (reference is None) == ("reference_results" in roles):
        raise _fail("reference is present exactly when reference results were read")
    comparison = None
    if reference is not None:
        comparison = _parse_reference(reference, counts["requests"])
    return ImportedProviderCheck(
        provider=check.provider,
        model=check.model,
        sources=check.sources,
        endpoint=check.endpoint,
        temperature=check.temperature,
        max_tokens=check.max_tokens,
        completeness=check.completeness,
        counts=check.counts,
        finish_others_detail=check.finish_others_detail,
        reference=comparison,
        importer_version=check.importer_version,
        notes=tuple(notes),
    )


def _source_file(value: Any, number: int) -> SourceFile:
    name = f"source.files[{number}]"
    item = _object(value, name, {"role", "filename", "sha256", "bytes"})
    if item["role"] not in SOURCE_ROLES:
        raise _fail(f"{name}.role must be one of {', '.join(SOURCE_ROLES)}")
    if not isinstance(item["filename"], str) or not item["filename"]:
        raise _fail(f"{name}.filename must be a non-empty string")
    if not isinstance(item["sha256"], str) or not _SHA256.fullmatch(item["sha256"]):
        raise _fail(f"{name}.sha256 must be a lowercase hex sha256")
    return SourceFile(
        role=item["role"],
        filename=item["filename"],
        sha256=item["sha256"],
        bytes=_int(item["bytes"], f"{name}.bytes"),
    )


def _parse_reference(value: Any, requests: int) -> ReferenceComparison:
    reference = _object(
        value,
        "reference",
        {
            "model",
            "provenance",
            "rows",
            "paired_rows",
            "unpaired",
            "no_finish_reason",
            "compared_pairs",
            "confusion",
            "metrics",
        },
    )
    if not isinstance(reference["model"], str) or not reference["model"]:
        raise _fail("reference.model must be a non-empty string")
    if reference["provenance"] != DERIVED:
        raise _fail(f"reference.provenance must be {DERIVED}")
    unpaired = _object(
        reference["unpaired"], "reference.unpaired", {"results_only", "reference_only"}
    )
    missing = _object(
        reference["no_finish_reason"],
        "reference.no_finish_reason",
        {"results", "reference", "both"},
    )
    raw_confusion = _object(
        reference["confusion"], "reference.confusion", set(CONFUSION_NAMES)
    )
    comparison = ReferenceComparison(
        model=reference["model"],
        rows=_int(reference["rows"], "reference.rows"),
        paired_rows=_int(reference["paired_rows"], "reference.paired_rows"),
        results_only=_int(unpaired["results_only"], "reference.unpaired.results_only"),
        reference_only=_int(
            unpaired["reference_only"], "reference.unpaired.reference_only"
        ),
        no_finish_reason_results=_int(
            missing["results"], "reference.no_finish_reason.results"
        ),
        no_finish_reason_reference=_int(
            missing["reference"], "reference.no_finish_reason.reference"
        ),
        no_finish_reason_both=_int(missing["both"], "reference.no_finish_reason.both"),
        confusion={
            name: _labelled_count(raw_confusion[name], f"reference.confusion.{name}")
            for name in CONFUSION_NAMES
        },
    )
    excluded = (
        comparison.no_finish_reason_results
        + comparison.no_finish_reason_reference
        + comparison.no_finish_reason_both
    )
    if (
        _int(reference["compared_pairs"], "reference.compared_pairs")
        != comparison.compared_pairs
        or comparison.compared_pairs + excluded != comparison.paired_rows
        or comparison.paired_rows + comparison.results_only != requests
        or comparison.paired_rows + comparison.reference_only != comparison.rows
        or comparison.paired_rows == 0
    ):
        raise _fail("reference pair counts do not add up")
    metrics = _object(reference["metrics"], "reference.metrics", set(REFERENCE_METRICS))
    for name, expected in comparison.metrics.items():
        _check_ratio(
            metrics[name],
            f"reference.metrics.{name}",
            expected,
            REFERENCE_METRICS[name],
        )
    return comparison
