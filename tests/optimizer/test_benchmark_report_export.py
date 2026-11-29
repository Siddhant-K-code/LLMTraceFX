"""`export benchmark-report`: sweeps as llm-d Benchmark Report v0.2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llmtracefx.optimizer import cli
from llmtracefx.optimizer.export import ExportError
from llmtracefx.optimizer.export.benchmark_report import build_benchmark_reports
from llmtracefx.optimizer.load.api_worker import (
    TPOT_DERIVED,
    ApiRequestSpec,
    RequestRow,
)
from llmtracefx.optimizer.load.dispatcher import DispatchContext
from llmtracefx.optimizer.load.sweep import (
    SweepRun,
    build_points,
    point_specs,
    run_points,
    sweep_document,
    sweep_plan_document,
)

# jsonschema is not a declared dependency. It arrives with the legacy extra,
# which CI and `make install-dev` install. Without it, the shared checks keep
# the unit assertions and the dedicated schema test below skips visibly.
try:
    import jsonschema
except ImportError:  # pragma: no cover - depends on installed extras
    jsonschema = None

SCHEMA = json.loads(
    (
        Path(__file__).parent / "fixtures/benchmark_report/br_v0_2_json_schema.json"
    ).read_text(encoding="utf-8")
)
# The committed JSON Schema does not carry the per-field unit rules; the
# upstream pydantic validators do. These are the units LLMTraceFX writes.
EXPECTED_UNITS = {
    ("latency", "time_to_first_token"): "ms",
    ("latency", "time_per_output_token"): "ms/token",
    ("latency", "request_latency"): "ms",
    ("requests", "input_length"): "count",
    ("requests", "output_length"): "count",
    ("throughput", "input_token_rate"): "tokens/s",
    ("throughput", "output_token_rate"): "tokens/s",
    ("throughput", "total_token_rate"): "tokens/s",
    ("throughput", "request_rate"): "queries/s",
}


def _sender(
    *, fail: set[int] | None = None, prompt_tokens: Any = 7, output_tokens: Any = 10
) -> Any:
    fail = fail or set()

    def send(spec: ApiRequestSpec, context: DispatchContext) -> RequestRow:
        ok = context.index not in fail
        now = context.clock() - context.clock_origin
        prompt = (
            prompt_tokens(context.index) if callable(prompt_tokens) else prompt_tokens
        )
        return RequestRow(
            index=context.index,
            sent=True,
            dispatched_offset_s=context.dispatched_offset_s,
            completed_offset_s=max(now, context.dispatched_offset_s + 0.01),
            success=ok,
            failure_category=None if ok else "http_status",
            http_status=200 if ok else 503,
            ttft_ms=40.0 + context.index if ok else None,
            e2e_ms=100.0 + context.index if ok else None,
            tpot_ms=5.0 if ok else None,
            tpot_status=TPOT_DERIVED if ok else None,
            output_tokens=output_tokens if ok else None,
            prompt_tokens=prompt if ok else None,
        )

    return send


def _sweep(
    tmp_path: Path,
    send: Any,
    *,
    points: Any = None,
    mode: str = "concurrency",
    **kw: Any,
) -> dict[str, Any]:
    points = points or build_points(concurrency=[1, 2])
    run = SweepRun(
        points=points,
        send=send,
        specs_for=lambda point: point_specs(["p"], 4, point_index=point.index),
        output_dir=tmp_path,
        max_dispatch_lag_ms=10_000,
        **kw,
    )
    return sweep_document(
        mode=mode,
        load={"requests_per_point": 4},
        slo=None,
        request_plan={"model_id": "org/model", "config_hash": "abc"},
        workload={"prompt_count": 1},
        points=run_points(run),
        planned_points=len(points),
        finished=True,
        started_at_utc="2026-11-25T10:00:00Z",
    )


def _aggregate(report: dict[str, Any]) -> dict[str, Any]:
    return report["results"]["request_performance"]["aggregate"]


def _assert_valid(report: dict[str, Any]) -> None:
    if jsonschema is not None:
        jsonschema.Draft202012Validator(SCHEMA).validate(report)
    aggregate = _aggregate(report)
    for (group, field), units in EXPECTED_UNITS.items():
        stats = aggregate.get(group, {}).get(field)
        if stats is not None:
            assert stats["units"] == units, (group, field)


def test_reports_validate_against_upstream_schema(tmp_path: Path) -> None:
    validator = pytest.importorskip("jsonschema").Draft202012Validator(SCHEMA)
    closed = _sweep(tmp_path / "closed", _sender())
    rate = _sweep(
        tmp_path / "rate",
        _sender(prompt_tokens=None, output_tokens=None),
        points=build_points(request_rates=[200.0], seed=3),
        mode="request_rate",
    )
    for sweep in (closed, rate):
        for point in build_benchmark_reports(sweep).points:
            validator.validate(point.report)


def test_closed_loop_points_map_to_valid_reports(tmp_path: Path) -> None:
    sweep = _sweep(tmp_path, _sender())
    built = build_benchmark_reports(sweep)
    assert [p.file_name for p in built.points] == [
        "benchmark_report_v0_2_p00.json",
        "benchmark_report_v0_2_p01.json",
    ]
    for point, built_point in zip(sweep["points"], built.points, strict=True):
        report = built_point.report
        _assert_valid(report)
        assert report["kind"] == "benchmark-report"
        assert report["version"] == "0.2.1"
        load = report["scenario"]["load"]["standardized"]
        assert load["concurrency"] == point["policy"]["concurrency"]
        assert "rate_qps" not in load
        assert load["tool"] == sweep["dispatcher"]["name"]
        assert load["input_seq_len"] == {"distribution": "fixed", "value": 7}
        assert report["scenario"]["load"]["native"]["config"]["model_id"] == "org/model"
        aggregate = _aggregate(report)
        assert aggregate["requests"] == {
            "total": 4,
            "failures": 0,
            "incomplete": 0,
            "input_length": aggregate["requests"]["input_length"],
            "output_length": aggregate["requests"]["output_length"],
        }
        ttft = aggregate["latency"]["time_to_first_token"]
        source = point["latency"]["ttft_ms"]
        assert {k: ttft[k] for k in ("mean", "p50", "p99", "max")} == {
            k: source[k] for k in ("mean", "p50", "p99", "max")
        }
        # Only what LLMTraceFX measures is written.
        assert set(aggregate["latency"]) == {
            "time_to_first_token",
            "time_per_output_token",
            "request_latency",
        }
        assert "stddev" not in ttft and "p25" not in ttft
        throughput = aggregate["throughput"]
        window = point["throughput"]["window_seconds"]["value"]
        assert throughput["input_token_rate"]["mean"] == pytest.approx(4 * 7 / window)
        assert throughput["output_token_rate"]["mean"] == pytest.approx(
            point["throughput"]["succeeded_output_tokens_per_second"]["value"]
        )
        assert throughput["total_token_rate"]["mean"] == pytest.approx(4 * 17 / window)
        assert throughput["request_rate"]["mean"] == pytest.approx(4 / window)
    first, second = (p.report["run"] for p in built.points)
    assert first["eid"] == second["eid"]
    assert first["uid"] != second["uid"]
    assert build_benchmark_reports(sweep).points[0].report["run"] == first


def test_rate_points_set_rate_qps_not_concurrency(tmp_path: Path) -> None:
    sweep = _sweep(
        tmp_path,
        _sender(prompt_tokens=lambda index: 5 + index),
        points=build_points(request_rates=[200.0], seed=3),
        mode="request_rate",
    )
    (built,) = build_benchmark_reports(sweep).points
    _assert_valid(built.report)
    load = built.report["scenario"]["load"]["standardized"]
    assert load["rate_qps"] == 200.0
    assert "concurrency" not in load
    assert load["input_seq_len"] == {
        "distribution": "other",
        "value": 6.5,
        "min": 5,
        "max": 8,
    }


def test_warmup_is_left_out_and_failures_are_counted(tmp_path: Path) -> None:
    sweep = _sweep(
        tmp_path,
        _sender(fail={0, 3}),
        points=build_points(concurrency=[1]),
        warmup_requests=1,
    )
    (built,) = build_benchmark_reports(sweep).points
    _assert_valid(built.report)
    requests = _aggregate(built.report)["requests"]
    assert (requests["total"], requests["failures"], requests["incomplete"]) == (
        3,
        1,
        0,
    )
    assert requests["output_length"]["mean"] == 10.0


def test_unreported_tokens_leave_out_load_and_token_rates(tmp_path: Path) -> None:
    sweep = _sweep(
        tmp_path,
        _sender(prompt_tokens=None, output_tokens=None),
        points=build_points(concurrency=[1]),
    )
    built = build_benchmark_reports(sweep)
    (point,) = built.points
    _assert_valid(point.report)
    assert "scenario" not in point.report
    aggregate = _aggregate(point.report)
    assert set(aggregate["throughput"]) == {"request_rate"}
    assert "input_length" not in aggregate["requests"]
    assert any("scenario.load is left out" in note for note in built.notes)


def test_cli_writes_one_file_per_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sweep_dir = tmp_path / "sweep"
    sweep_dir.mkdir()
    (sweep_dir / "sweep.json").write_text(
        json.dumps(_sweep(tmp_path, _sender())), encoding="utf-8"
    )
    out = tmp_path / "reports"
    args = cli.build_parser().parse_args(
        ["export", "benchmark-report", str(sweep_dir), "--output-dir", str(out)]
    )
    assert args.func(args) == 0
    files = sorted(path.name for path in out.iterdir())
    assert files == ["benchmark_report_v0_2_p00.json", "benchmark_report_v0_2_p01.json"]
    for name in files:
        _assert_valid(json.loads((out / name).read_text(encoding="utf-8")))
    assert "2 Benchmark Report v0.2 files" in capsys.readouterr().out
    # A second export into the same directory would mix two sweeps' points.
    assert args.func(args) == 1
    assert "already holds Benchmark Reports" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (
            sweep_plan_document(
                mode="concurrency",
                load={},
                slo=None,
                request_plan={},
                workload={},
                points=build_points(concurrency=[1]),
                requests_per_point=1,
            ),
            "sweep plan",
        ),
        ({"schema_version": "1.0", "run_id": "r"}, "not a load sweep"),
        ({"kind": "llmtracefx.load_sweep", "schema_version": 99}, "schema_version"),
        (
            {"kind": "llmtracefx.load_sweep", "schema_version": 1, "points": []},
            "no completed",
        ),
    ],
)
def test_non_sweeps_are_refused(document: dict[str, Any], message: str) -> None:
    with pytest.raises(ExportError, match=message):
        build_benchmark_reports(document)


def test_cli_refusal_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"schema_version": "1.0"}), encoding="utf-8")
    args = cli.build_parser().parse_args(
        ["export", "benchmark-report", str(record), "--output-dir", str(tmp_path / "o")]
    )
    assert args.func(args) == 1
    assert "not a load sweep" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
