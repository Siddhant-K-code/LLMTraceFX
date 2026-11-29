"""Map one test from a llama.cpp ``llama-bench -o json`` or ``-o jsonl`` file.

Keys, types and statistics follow ``tools/llama-bench/llama-bench.cpp`` at
llama.cpp commit ``f8caa5e`` (build b12535). ``-o json`` writes an array of
test objects and ``-o jsonl`` writes one object per line; both hold the same
keys. A test is one combination of settings (for example ``pp512`` or
``tg128``) repeated ``-r`` times on a single sequence, so a file usually holds
several tests and ``--benchmark INDEX`` picks one.

Each repetition times ``n_prompt`` prompt tokens followed by ``n_gen``
generated tokens; warmup and the ``n_depth`` context fill run before the
timer starts. ``samples_ns`` holds one time per repetition in nanoseconds and
``samples_ts`` the matching rate, ``1e9 * (n_prompt + n_gen) / ns``.
``avg_ts`` and ``stddev_ts`` are the mean and sample standard deviation of
those per-repetition rates, not total tokens over total time. LLMTraceFX
checks ``avg_ns``, ``avg_ts``, ``stddev_ts`` and ``samples_ts`` against
``samples_ns``, so a build that changes these definitions is refused instead
of compared.
``stddev_ns`` is not imported: llama-bench computes it in unsigned 64-bit
integers, which overflow once the summed squared times pass 2^64 ns^2.

llama-bench exits without writing a test when any repetition fails, so a
written test has no failed repetitions. The file does not record warmup
(``--no-warmup``), ``--numa``, ``--prio`` or ``--delay``. The llama.cpp build
is the engine under test, so it is kept in ``run`` rather than as the tool
version and the gate can compare builds.
"""

from __future__ import annotations

import json
import math
from typing import Any

from .artifact import (
    DERIVED,
    LLAMA_BENCH_TOOL,
    METRIC_DIRECTIONS,
    BenchmarkImportError,
    ImportedBenchmark,
    ImportedMetric,
    ImportedSource,
    ImportedTotal,
    ImportedValue,
    LoadValue,
    finite_number,
    parse_json_document,
)

_SIGNATURE = ("build_commit", "build_number", "n_prompt", "n_gen", "avg_ts")
_SAMPLES = ("samples_ns", "samples_ts")
FAILED_SOURCE = "none: llama-bench exits without writing a test that fails"
NOT_RECORDED = "warmup (--no-warmup), --numa, --prio, --delay"
_INVALID_HINT = (
    "llama-bench writes the closing ] of a -o json array only after the last "
    "test, so a run that exited early leaves it unterminated, and it writes "
    "inf or nan when a rate cannot be computed"
)
# Settings and machine details copied as strings into ``run``.
_RUN_FIELDS = (
    "build_commit",
    "build_number",
    "cpu_info",
    "gpu_info",
    "backends",
    "devices",
    "model_size",
    "model_n_params",
    "n_batch",
    "n_ubatch",
    "n_threads",
    "cpu_mask",
    "cpu_strict",
    "poll",
    "type_k",
    "type_v",
    "n_gpu_layers",
    "n_cpu_moe",
    "split_mode",
    "main_gpu",
    "no_kv_offload",
    "flash_attn",
    "tensor_split",
    "tensor_buft_overrides",
    "load_mode",
    "lazy_mode",
    "embeddings",
    "no_op_offload",
    "no_host",
    "repack",
    "fit_target",
    "fit_min_ctx",
    "test_time",
)
_LOAD_FIELDS = ("n_prompt", "n_gen", "n_depth")
# Read for the model id, checks and statistics.
_CONSUMED = {
    "model_filename",
    "model_type",
    "avg_ns",
    "avg_ts",
    "stddev_ts",
    "stddev_ns",
    *_SAMPLES,
    *_RUN_FIELDS,
    *_LOAD_FIELDS,
}
# Keys left out when listing how the tests in a file differ: the test name
# already shows the load, and the rest are results.
_NOT_DESCRIBED = {
    *_LOAD_FIELDS,
    *_SAMPLES,
    "test_time",
    "avg_ns",
    "stddev_ns",
    "avg_ts",
    "stddev_ts",
}

_RATE_NOTES = (
    "Per repetition, (n_prompt + n_gen) tokens divided by the time to process "
    "n_prompt prompt tokens and then generate n_gen tokens on one sequence.",
    "mean is over repetitions (avg_ts), not total tokens over total time.",
    "Warmup and the n_depth context fill are not timed.",
)
_STD_NOTE = "std is llama-bench's sample standard deviation (n - 1) over repetitions."
_TIME_NOTES = (
    "Mean time of one repetition. llama-bench writes avg_ns in nanoseconds "
    "(integer division of the sum); LLMTraceFX divides by 1e6 to give ms.",
    "stddev_ns is not imported: llama-bench computes it in unsigned 64-bit "
    "integers, which overflow for repetitions longer than about 1.9 s at 5 "
    "repetitions.",
)


def _is_test(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and all(key in data for key in _SIGNATURE)
        and any(key in data for key in _SAMPLES)
        and "kind" not in data
    )


def _lines(text: str) -> list[tuple[int, str]]:
    return [
        (number, line)
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]


def looks_like_llama_bench(text: str) -> bool:
    """Whether ``text`` is a llama-bench ``-o json`` array or ``-o jsonl`` file."""
    if text.lstrip().startswith("["):
        try:
            data = parse_json_document(text, "file")
        except BenchmarkImportError:
            return False
        return isinstance(data, list) and bool(data) and _is_test(data[0])
    lines = _lines(text)
    if not lines:
        return False
    try:
        return _is_test(parse_json_document(lines[0][1], "line"))
    except BenchmarkImportError:
        return False


def _tests(text: str) -> list[dict[str, Any]]:
    if text.lstrip().startswith("["):
        try:
            data = parse_json_document(text, "the file")
        except BenchmarkImportError as exc:
            raise BenchmarkImportError(f"{exc} ({_INVALID_HINT})") from exc
        if not isinstance(data, list):
            raise BenchmarkImportError("the file is not a JSON array")
        items = [(f"item {index}", item) for index, item in enumerate(data)]
    else:
        items = []
        for number, line in _lines(text):
            label = f"line {number}"
            try:
                items.append((label, parse_json_document(line, label)))
            except BenchmarkImportError as exc:
                raise BenchmarkImportError(f"{exc} ({_INVALID_HINT})") from exc
    for label, item in items:
        if not _is_test(item):
            raise BenchmarkImportError(
                f"{label} is not a llama-bench test (expected "
                f"{', '.join(_SIGNATURE)} and samples_ns)"
            )
    if not items:
        raise BenchmarkImportError("the file holds no llama-bench test")
    return [item for _, item in items]


def _name(data: dict[str, Any]) -> str:
    """The test name llama-bench prints in its markdown table, e.g. pp512."""
    n_prompt, n_gen, n_depth = (data.get(key) for key in _LOAD_FIELDS)
    if n_prompt and n_gen:
        name = f"pp{n_prompt}+tg{n_gen}"
    elif n_gen:
        name = f"tg{n_gen}"
    else:
        name = f"pp{n_prompt}"
    return f"{name} @ d{n_depth}" if n_depth else name


def _shown(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if key == "model_filename" and isinstance(value, str):
        return _file_name(value)
    return json.dumps(value) if isinstance(value, (str, list, dict)) else str(value)


def _describe(index: int, data: dict[str, Any], differing: list[str]) -> str:
    parts = [_name(data), *(f"{key}={_shown(data, key)}" for key in differing)]
    return f"{index}: {' '.join(parts)}"


def _select(tests: list[dict[str, Any]], index: int | None) -> int:
    if index is None:
        if len(tests) == 1:
            return 0
        keys = dict.fromkeys(key for test in tests for key in test)
        differing = [
            key
            for key in keys
            if key not in _NOT_DESCRIBED
            and len({json.dumps(test.get(key)) for test in tests}) > 1
        ]
        listed = "; ".join(
            _describe(i, test, differing) for i, test in enumerate(tests)
        )
        raise BenchmarkImportError(
            f"the file holds {len(tests)} tests; choose one with "
            f"--benchmark INDEX ({listed})"
        )
    if not 0 <= index < len(tests):
        raise BenchmarkImportError(
            f"--benchmark {index} is out of range; the file holds {len(tests)} "
            "test(s), indexed from 0"
        )
    return index


def _int(data: dict[str, Any], key: str, minimum: int) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise BenchmarkImportError(f"{key} must be an integer >= {minimum}")
    return value


def _number(data: dict[str, Any], key: str) -> float:
    number = finite_number(data.get(key))
    if number is None or number < 0:
        raise BenchmarkImportError(f"{key} must be a finite number >= 0")
    return number


def _string(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise BenchmarkImportError(f"{key} must be a non-empty string")
    return value


def _setting(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if finite_number(value) is None:
        raise BenchmarkImportError(f"{key} must be a string, number, boolean or null")
    return str(value)


def _samples(data: dict[str, Any], tokens: int) -> tuple[list[int], list[float]]:
    times = data.get("samples_ns")
    if not isinstance(times, list) or not times:
        raise BenchmarkImportError("samples_ns must be a non-empty list")
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value > 0
        for value in times
    ):
        raise BenchmarkImportError("samples_ns must hold integers > 0")
    rates = data.get("samples_ts")
    if not isinstance(rates, list) or len(rates) != len(times):
        raise BenchmarkImportError(
            "samples_ts must be a list as long as samples_ns "
            f"({len(times)} repetitions)"
        )
    expected = [1e9 * tokens / value for value in times]
    for index, (rate, want) in enumerate(zip(rates, expected, strict=True)):
        number = finite_number(rate)
        # llama-bench writes samples_ts with 6 significant digits.
        if number is None or abs(number - want) > 1e-5 * want:
            raise BenchmarkImportError(
                f"samples_ts[{index}] is not 1e9 * (n_prompt + n_gen) / "
                f"samples_ns[{index}]"
            )
    return times, expected


def _check_means(data: dict[str, Any], times: list[int], rates: list[float]) -> None:
    if _int(data, "avg_ns", 0) != sum(times) // len(times):
        raise BenchmarkImportError("avg_ns is not the mean of samples_ns")
    mean = sum(rates) / len(rates)
    # llama-bench writes avg_ts with 6 decimal places.
    if abs(_number(data, "avg_ts") - mean) > 1e-6 + 1e-9 * mean:
        raise BenchmarkImportError(
            "avg_ts is not the mean of the per-repetition rates "
            "1e9 * (n_prompt + n_gen) / samples_ns"
        )
    n = len(rates)
    std = _number(data, "stddev_ts")
    if n == 1:
        expected, tolerance = 0.0, 0.0
    else:
        # llama-bench's formula, sqrt(sum(x^2)/(n-1) - mean^2*n/(n-1)), cancels
        # badly; allow for its rounding error as well as the 6 written decimals.
        square_mean = sum(rate * rate for rate in rates) / (n - 1)
        variance = square_mean - mean * mean * n / (n - 1)
        expected = math.sqrt(max(variance, 0.0))
        tolerance = 1e-6 + math.sqrt(64 * 2.3e-16 * square_mean)
    if abs(std - expected) > tolerance:
        raise BenchmarkImportError(
            "stddev_ts is not the sample standard deviation (n - 1) of the "
            "per-repetition rates"
        )


def _file_name(path: str) -> str:
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] or path


def _model_id(data: dict[str, Any]) -> str:
    # Keep the file name only: paths differ between machines.
    name = _file_name(_string(data, "model_filename"))
    return f"{name} ({_string(data, 'model_type')})"


def _totals(
    reps: int, n_prompt: int, n_gen: int, times: list[int]
) -> dict[str, ImportedTotal]:
    return {
        "completed_requests": ImportedTotal(
            value=reps,
            unit="repetitions",
            source_key="len(samples_ns)",
            provenance=DERIVED,
        ),
        "failed_requests": ImportedTotal(
            value=0, unit="repetitions", source_key=FAILED_SOURCE, provenance=DERIVED
        ),
        "total_input_tokens": ImportedTotal(
            value=n_prompt * reps,
            unit="tokens",
            source_key="n_prompt * len(samples_ns)",
            provenance=DERIVED,
        ),
        "total_output_tokens": ImportedTotal(
            value=n_gen * reps,
            unit="tokens",
            source_key="n_gen * len(samples_ns)",
            provenance=DERIVED,
        ),
        "duration": ImportedTotal(
            value=sum(times) / 1e6,
            unit="ms",
            source_key="sum(samples_ns) / 1e6",
            provenance=DERIVED,
        ),
    }


def _metrics(data: dict[str, Any], reps: int) -> dict[str, ImportedMetric]:
    directions = METRIC_DIRECTIONS[LLAMA_BENCH_TOOL]
    rate_stats = {"mean": ImportedValue(_number(data, "avg_ts"), "avg_ts")}
    rate_notes: tuple[str, ...] = _RATE_NOTES
    if reps >= 2:
        rate_stats["std"] = ImportedValue(_number(data, "stddev_ts"), "stddev_ts")
        rate_notes += (_STD_NOTE,)
    return {
        "tokens_per_second": ImportedMetric(
            unit="tokens/s",
            direction=directions["tokens_per_second"],
            stats=rate_stats,
            notes=rate_notes,
        ),
        "repetition_time_ms": ImportedMetric(
            unit="ms",
            direction=directions["repetition_time_ms"],
            stats={"mean": ImportedValue(_int(data, "avg_ns", 0) / 1e6, "avg_ns")},
            notes=_TIME_NOTES,
        ),
    }


def import_llama_bench(
    text: str,
    *,
    sha256: str,
    filename: str,
    importer_version: str | None,
    test: int | None = None,
) -> ImportedBenchmark:
    tests = _tests(text)
    data = tests[_select(tests, test)]
    load: dict[str, LoadValue] = {key: _int(data, key, 0) for key in _LOAD_FIELDS}
    n_prompt, n_gen = _int(data, "n_prompt", 0), _int(data, "n_gen", 0)
    if n_prompt + n_gen == 0:
        raise BenchmarkImportError("n_prompt + n_gen must be at least 1")
    times, rates = _samples(data, n_prompt + n_gen)
    _check_means(data, times, rates)
    reps = len(times)
    load["repetitions"] = reps
    run: dict[str, str | None] = {
        "test": _name(data),
        **{key: _setting(data, key) for key in _RUN_FIELDS},
        "not_recorded": NOT_RECORDED,
    }
    return ImportedBenchmark(
        source=ImportedSource(
            tool=LLAMA_BENCH_TOOL,
            sha256=sha256,
            filename=filename,
            tool_version=None,
            schema_version=None,
        ),
        model_id=_model_id(data),
        endpoint={},
        load=load,
        totals=_totals(reps, n_prompt, n_gen, times),
        metrics=_metrics(data, reps),
        run=run,
        unmapped_keys=tuple(sorted(key for key in data if key not in _CONSUMED)),
        importer_version=importer_version,
    )
