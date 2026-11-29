"""Tests for the native Perfetto protobuf export.

The output is decoded with a small wire-format reader written here, so the
tests check field numbers and wire types, not just that bytes exist. Field
numbers follow google/perfetto 1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d.
"""

from __future__ import annotations

import json
import struct
from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from test_export import api_run, run_cli
from test_gpu_energy import run_in_window, window_evidence, write_run
from test_load_sweep import _run, _sender

from llmtracefx.optimizer.export import (
    ExportError,
    build_trace,
    render_chrome_trace,
    render_perfetto_proto,
    render_sweep_perfetto_proto,
)
from llmtracefx.optimizer.load.sweep import build_points, run_points, sweep_document
from llmtracefx.optimizer.schema import Measurement, MetricProvenance, TimingMetrics

SLICE_BEGIN, SLICE_END, INSTANT, COUNTER = 1, 2, 3, 4

# --- wire format reader -------------------------------------------------------


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, at


def fields(data: bytes) -> dict[int, list[tuple[int, Any]]]:
    """Field number to [(wire type, raw value)] in order."""
    out: dict[int, list[tuple[int, Any]]] = defaultdict(list)
    at = 0
    while at < len(data):
        key, at = _varint(data, at)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, at = _varint(data, at)
        elif wire == 1:
            value, at = data[at : at + 8], at + 8
        elif wire == 2:
            size, at = _varint(data, at)
            value, at = data[at : at + size], at + size
        else:
            raise AssertionError(f"unexpected wire type {wire} for field {number}")
        out[number].append((wire, value))
    assert at == len(data)
    return out


def one(message: dict[int, list[tuple[int, Any]]], number: int, wire: int) -> Any:
    (entry,) = message[number]
    assert entry[0] == wire, (number, entry[0])
    return entry[1]


def opt(message: dict[int, list[tuple[int, Any]]], number: int, wire: int) -> Any:
    return one(message, number, wire) if number in message else None


def signed(value: int) -> int:
    return value - (1 << 64) if value >= 1 << 63 else value


def annotation(raw: bytes) -> tuple[str, Any]:
    message = fields(raw)
    if 10 not in message:  # array element
        return "", _value(message)
    name = one(message, 10, 2).decode()
    return name, _value(message)


def _value(message: dict[int, list[tuple[int, Any]]]) -> Any:
    if 12 in message:
        return [annotation(raw)[1] for wire, raw in message[12] if wire == 2]
    if 2 in message:
        return bool(one(message, 2, 0))
    if 3 in message:
        return one(message, 3, 0)
    if 4 in message:
        return signed(one(message, 4, 0))
    if 5 in message:
        return struct.unpack("<d", one(message, 5, 1))[0]
    if 6 in message:
        return one(message, 6, 2).decode()
    raise AssertionError(f"annotation has no supported value: {sorted(message)}")


@dataclass
class Track:
    uuid: int
    name: str
    parent: int | None
    rank: int | None
    description: str | None
    counter: dict[int, list[tuple[int, Any]]] | None
    explicit_children: bool


@dataclass
class Event:
    ts: int
    type: int
    track: int
    name: str | None
    categories: list[str]
    annotations: dict[str, Any]
    counter: int | float | None
    flow_ids: list[int] = field(default_factory=list)
    terminating_flow_ids: list[int] = field(default_factory=list)


@dataclass
class Decoded:
    clock: dict[int, list[tuple[int, Any]]]
    tracks: dict[int, Track]
    events: list[Event]

    def track_named(self, name: str) -> list[Track]:
        return [track for track in self.tracks.values() if track.name == name]

    def on(self, tracks: list[Track]) -> list[Event]:
        uuids = {track.uuid for track in tracks}
        return [event for event in self.events if event.track in uuids]


def decode(data: bytes) -> Decoded:
    packets = [one({1: [entry]}, 1, 2) for entry in fields(data)[1]]
    assert packets
    clock = None
    tracks: dict[int, Track] = {}
    events: list[Event] = []
    for position, raw in enumerate(packets):
        packet = fields(raw)
        assert one(packet, 10, 0) == 1  # trusted_packet_sequence_id
        if position == 0:
            assert one(packet, 13, 0) == 1  # SEQ_INCREMENTAL_STATE_CLEARED
            assert one(packet, 87, 0) == 1  # first_packet_on_sequence
            clock = fields(one(packet, 6, 2))
            continue
        assert 13 not in packet
        if 60 in packet:
            body = fields(one(packet, 60, 2))
            uuid = one(body, 1, 0)
            assert uuid not in tracks
            counter = opt(body, 8, 2)
            tracks[uuid] = Track(
                uuid=uuid,
                name=one(body, 2, 2).decode(),
                parent=opt(body, 5, 0),
                rank=opt(body, 12, 0),
                description=(None if 14 not in body else one(body, 14, 2).decode()),
                counter=None if counter is None else fields(counter),
                explicit_children=opt(body, 11, 0) == 3,
            )
            continue
        body = fields(one(packet, 11, 2))
        for legacy in (36, 42):  # deprecated flow fields
            assert legacy not in body
        double = opt(body, 44, 1)
        events.append(
            Event(
                ts=one(packet, 8, 0),
                type=one(body, 9, 0),
                track=one(body, 11, 0),
                name=None if 23 not in body else one(body, 23, 2).decode(),
                categories=[value.decode() for _, value in body.get(22, [])],
                annotations=dict(annotation(value) for _, value in body.get(4, [])),
                counter=(
                    struct.unpack("<d", double)[0]
                    if double is not None
                    else opt(body, 30, 0)
                ),
                flow_ids=[_fixed64(entry) for entry in body.get(47, [])],
                terminating_flow_ids=[_fixed64(entry) for entry in body.get(48, [])],
            )
        )
    assert clock is not None
    for track in tracks.values():
        assert track.parent is None or track.parent in tracks
    for event in events:
        assert event.track in tracks
    assert [event.ts for event in events] == sorted(event.ts for event in events)
    return Decoded(clock=clock, tracks=tracks, events=events)


def _fixed64(entry: tuple[int, Any]) -> int:
    wire, raw = entry
    assert wire == 1  # proto2 repeated fixed64, not packed
    value: int = struct.unpack("<Q", raw)[0]
    return value


def slices(events: list[Event]) -> list[tuple[int, int, Event]]:
    """(begin, end, begin event) per slice; asserts each track nests."""
    stacks: dict[int, list[Event]] = defaultdict(list)
    out: list[tuple[int, int, Event]] = []
    for event in events:
        if event.type == SLICE_BEGIN:
            stacks[event.track].append(event)
        elif event.type == SLICE_END:
            assert event.name is None and not event.annotations
            begin = stacks[event.track].pop()
            out.append((begin.ts, event.ts, begin))
    assert all(not stack for stack in stacks.values())
    return sorted(out, key=lambda item: (item[0], -item[1]))


def realtime_origin(decoded: Decoded) -> int:
    clocks = {}
    for _, raw in decoded.clock[1]:
        clock = fields(raw)
        clocks[one(clock, 1, 0)] = opt(clock, 2, 0) or 0
    assert one(decoded.clock, 2, 0) == 6  # primary trace clock is BOOTTIME
    assert clocks[6] == 0
    return int(clocks[1])


def windowed_run(day: int = 1) -> Any:
    """A record whose 800 ms run sits inside :func:`window_evidence`."""
    total = Measurement(
        value=800.0, provenance=MetricProvenance.MEASURED_NATIVE, unit="ms"
    )
    return run_in_window(day, timing=TimingMetrics(total=total))


# --- one run ---------------------------------------------------------------------


def test_run_trace_decodes_to_nested_spans_instants_and_counter(
    tmp_path: Path,
) -> None:
    record, evidence = api_run(tmp_path)
    model = build_trace(record, api_evidence=evidence)
    trace = render_perfetto_proto(model)
    decoded = decode(trace.data)

    root_track = decoded.track_named(f"llmtracefx {record.run_id}")[0]
    assert root_track.parent is None and root_track.explicit_children
    assert realtime_origin(decoded) == model.root.start_ns

    span_slices = slices(decoded.on(decoded.track_named("spans")))
    assert [item[2].name for item in span_slices] == [span.name for span in model.spans]
    assert trace.slices == len(model.spans)
    root_begin, root_end, root_event = span_slices[0]
    assert root_begin == 0 and root_event.categories == ["llmtracefx.root"]
    assert root_end == model.root.end_ns - model.root.start_ns
    assert root_event.annotations["gen_ai.request.model"] == record.model.model_id
    for begin, end, event in span_slices[1:]:
        assert 0 <= begin <= end <= root_end
        assert event.categories == ["llmtracefx.phase"]
        assert event.annotations["llmtracefx.span.placement"] == "measured_offsets"

    sse = decoded.on(decoded.track_named("SSE events"))
    assert [event.type for event in sse] == [INSTANT] * len(model.root.events)
    assert [event.ts for event in sse] == [
        event.time_ns - model.root.start_ns for event in model.root.events
    ]

    (output,) = decoded.track_named("output characters (cumulative)")
    assert output.counter is not None
    assert one(output.counter, 3, 0) == 2  # UNIT_COUNT
    assert one(output.counter, 6, 2) == b"characters"
    chrome = [
        event
        for event in render_chrome_trace(model)["traceEvents"]
        if event["ph"] == "C"
    ]
    counted = decoded.on([output])
    assert [event.counter for event in counted] == [
        event["args"]["characters"] for event in chrome
    ]
    assert [event.ts for event in counted] == [
        round(event["ts"] * 1000) for event in chrome
    ]
    assert trace.counter_tracks == 1 and trace.flows == 0


def test_same_inputs_give_the_same_bytes(tmp_path: Path) -> None:
    record, evidence = api_run(tmp_path)
    model = build_trace(record, api_evidence=evidence)
    assert render_perfetto_proto(model).data == render_perfetto_proto(model).data


def test_local_run_without_events_keeps_only_span_tracks() -> None:
    record = windowed_run()
    decoded = decode(render_perfetto_proto(build_trace(record)).data)
    assert not decoded.track_named("SSE events")
    assert not decoded.track_named("output characters (cumulative)")
    nested = slices(decoded.events)
    assert nested[0][2].categories == ["llmtracefx.root"]


# --- GPU power -------------------------------------------------------------------


def test_power_samples_become_watt_counters_on_the_wall_clock() -> None:
    record = windowed_run()
    evidence = window_evidence()
    trace = render_perfetto_proto(build_trace(record), gpu_energy=evidence)
    decoded = decode(trace.data)

    (track,) = decoded.track_named("GPU 0 power")
    assert track.counter is not None and one(track.counter, 6, 2) == b"W"
    assert track.description is not None and "alignment assumption" in track.description
    samples = evidence["devices"][0]["power_samples"]
    columns = samples["columns"]
    assert "power_mw" in columns
    origin = realtime_origin(decoded)
    window_ns = 1_767_225_600 * 10**9  # 2026-01-01T00:00:00Z
    assert origin == window_ns  # the window starts before the run
    counted = decoded.on([track])
    assert [event.counter for event in counted] == [
        row[columns.index("power_mw")] / 1000 for row in samples["values"]
    ]
    assert all(isinstance(event.counter, float) for event in counted)
    assert [event.ts for event in counted] == [
        round(row[columns.index("offset_ms")] * 1_000_000) for row in samples["values"]
    ]
    root = slices(decoded.on(decoded.track_named("spans")))[0]
    assert root[0] == 100_000_000  # the run starts 100 ms into the window


def test_dcgm_samples_are_watts_at_scrape_end() -> None:
    evidence = {
        "started_at": "2026-01-01T00:00:00Z",
        "ended_at": "2026-01-01T00:00:01Z",
        "source": "dcgm-exporter",
        "devices": [
            {
                "index": 3,
                "name": "H100",
                "power_samples": {
                    "columns": ["scrape_end_offset_ms", "power_w"],
                    "provenance": "measured_native",
                    "values": [[10.0, 300.5], [20.0, 310]],
                },
            },
            {"index": 4, "name": "H100", "power_samples": {"values": []}},
        ],
    }
    trace = render_perfetto_proto(build_trace(windowed_run()), gpu_energy=evidence)
    decoded = decode(trace.data)
    (track,) = decoded.track_named("GPU 3 power")
    assert track.description is not None and "scrape" in track.description
    counted = decoded.on([track])
    assert [(event.ts, event.counter) for event in counted] == [
        (0, 300.5),
        (10_000_000, 310.0),
    ]  # the first sample, 10 ms into the window, is the earliest time
    assert slices(decoded.events)[0][0] == 90_000_000
    assert trace.notes == ("GPU 4 power: the evidence has no power samples",)


def test_power_samples_with_unknown_columns_are_refused() -> None:
    evidence = {
        "started_at": "2026-01-01T00:00:00Z",
        "ended_at": "2026-01-01T00:00:01Z",
        "devices": [{"power_samples": {"columns": ["t", "p"], "values": [[0, 1]]}}],
    }
    with pytest.raises(ExportError, match="no power_mw or power_w"):
        render_perfetto_proto(build_trace(windowed_run()), gpu_energy=evidence)


def test_power_from_a_window_that_does_not_hold_the_run_is_left_out() -> None:
    evidence = window_evidence()
    trace = render_perfetto_proto(build_trace(windowed_run(5)), gpu_energy=evidence)
    decoded = decode(trace.data)
    assert not decoded.track_named("GPU 0 power")
    assert realtime_origin(decoded) == 1_767_571_200_100_000_000  # the run start
    assert trace.counter_tracks == 0
    assert trace.notes == (
        "GPU power: the run is not inside the evidence window "
        f"({evidence['started_at']} to {evidence['ended_at']}), "
        "so its samples are not drawn",
    )
    late = dict(_sweep(), started_at_utc="2026-01-01T00:00:00.500000Z")
    trace = render_sweep_perfetto_proto(late, gpu_energy=evidence)
    assert trace.notes[-1].startswith("GPU power: the sweep is not inside")


def test_events_out_of_order_or_before_the_start_still_decode(
    tmp_path: Path,
) -> None:
    record, evidence = api_run(tmp_path)
    events = evidence["timeline"]["events"]
    events[0], events[1] = events[1], events[0]
    sse = decode(render_perfetto_proto(build_trace(record, api_evidence=evidence)).data)
    times = [event.ts for event in sse.on(sse.track_named("SSE events"))]
    assert times == sorted(times)

    sweep = _sweep()
    sweep["points"][0]["requests"][0]["scheduled_offset_s"] = -0.15
    decoded = decode(render_sweep_perfetto_proto(sweep).data)
    assert realtime_origin(decoded) == 1_767_225_599_950_000_000
    first = decoded.on(decoded.track_named("scheduled dispatch"))[0]
    assert first.ts == 0 and first.name == "scheduled 0"


# --- load sweep ------------------------------------------------------------------


def _row(
    index: int,
    scheduled: float | None,
    dispatched: float | None,
    completed: float | None,
    *,
    success: bool = True,
    ttft_ms: float | None = 20.0,
) -> dict[str, Any]:
    return {
        "index": index,
        "sent": True,
        "scheduled_offset_s": scheduled,
        "dispatched_offset_s": dispatched,
        "completed_offset_s": completed,
        "success": success,
        "http_status": 200 if success else 503,
        "ttft_ms": ttft_ms,
        "e2e_ms": None,
    }


def _sweep() -> dict[str, Any]:
    return {
        "kind": "llmtracefx.load_sweep",
        "started_at_utc": "2026-01-01T00:00:00Z",
        "points": [
            {
                "index": 0,
                "label": "rate=10/s",
                "status": "failures",
                "load_context": {"started_at_utc": "2026-01-01T00:00:00.100000Z"},
                "scheduling": {"window_seconds": 1.0},
                "counts": {"sent": 4, "failed": 1},
                "requests": [
                    _row(0, 0.0, 0.001, 0.3),
                    _row(1, 0.1, 0.12, 0.5),
                    _row(2, 0.2, 0.25, 0.4, success=False, ttft_ms=None),
                    _row(3, 0.3, 0.31, None),
                    {"index": 4, "sent": False},
                ],
            },
            {
                "index": 1,
                "label": "concurrency=1",
                "status": "complete",
                "load_context": {"started_at_utc": "2026-01-01T00:00:01.200000Z"},
                "requests": [_row(0, None, 0.0, 0.2, ttft_ms=500.0)],
            },
        ],
    }


def test_sweep_requests_overlap_on_merged_lanes_with_flows_and_in_flight() -> None:
    trace = render_sweep_perfetto_proto(_sweep())
    decoded = decode(trace.data)
    assert realtime_origin(decoded) == 1_767_225_600 * 10**9

    (root,) = decoded.track_named("llmtracefx sweep 2026-01-01T00:00:00Z")
    lanes = decoded.track_named("requests")
    assert len(lanes) == 3  # requests 0, 1 and 2 overlap
    assert all(lane.parent == root.uuid for lane in lanes)
    assert len({lane.rank for lane in lanes}) == 1
    for lane in lanes:
        drawn = slices(decoded.on([lane]))
        assert all(item[0] >= previous[1] for previous, item in pairwise(drawn))
        assert all(event.ts >= 0 for event in decoded.on([lane]))
    requests = slices(decoded.on(lanes))
    assert [(item[0], item[1], item[2].name) for item in requests] == [
        (101_000_000, 400_000_000, "request 0"),
        (220_000_000, 600_000_000, "request 1"),
        (350_000_000, 500_000_000, "request 2 (failed)"),
        (1_200_000_000, 1_400_000_000, "request 0"),
    ]
    assert requests[1][2].annotations["point"] == "rate=10/s"
    assert requests[1][2].annotations["dispatched_offset_s"] == 0.12
    assert "e2e_ms" not in requests[1][2].annotations

    first_tokens = [e for e in decoded.on(lanes) if e.type == INSTANT]
    assert [(e.ts, e.name) for e in first_tokens] == [
        (121_000_000, "first token"),
        (240_000_000, "first token"),
    ]  # request 2 has no TTFT; 500 ms is past the end of the last request

    points = slices(decoded.on(decoded.track_named("points")))
    assert [(item[0], item[1], item[2].name) for item in points] == [
        (100_000_000, 1_100_000_000, "rate=10/s"),
        (1_200_000_000, 1_400_000_000, "concurrency=1"),
    ]
    assert points[0][2].annotations["counts.failed"] == 1

    scheduled = decoded.on(decoded.track_named("scheduled dispatch"))
    assert [(event.ts, event.name) for event in scheduled] == [
        (100_000_000, "scheduled 0"),
        (200_000_000, "scheduled 1"),
        (300_000_000, "scheduled 2"),
    ]
    begins = {
        e.terminating_flow_ids[0]: e
        for e in decoded.on(lanes)
        if e.terminating_flow_ids
    }
    assert len(begins) == 3 and trace.flows == 3
    for source in scheduled:
        (flow,) = source.flow_ids
        assert begins[flow].ts - source.ts == pytest.approx(
            {0: 1_000_000, 1: 20_000_000, 2: 50_000_000}[source.annotations["index"]]
        )

    (in_flight,) = decoded.track_named("requests in flight")
    assert in_flight.counter is not None and one(in_flight.counter, 3, 0) == 2
    levels = [(event.ts, event.counter) for event in decoded.on([in_flight])]
    assert levels == [
        (101_000_000, 1),
        (220_000_000, 2),
        (350_000_000, 3),
        (400_000_000, 2),
        (500_000_000, 1),
        (600_000_000, 0),
        (1_200_000_000, 1),
        (1_400_000_000, 0),
    ]
    assert trace.notes == (
        "1 sent requests have no dispatch or completion offset and are not drawn",
    )


def test_sweep_power_shares_the_timeline() -> None:
    evidence = dict(window_evidence(), ended_at="2026-01-01T00:00:02.000000Z")
    decoded = decode(render_sweep_perfetto_proto(_sweep(), gpu_energy=evidence).data)
    (track,) = decoded.track_named("GPU 0 power")
    assert len(decoded.on([track])) == len(
        evidence["devices"][0]["power_samples"]["values"]
    )
    assert decoded.on([track])[0].ts == 0


def test_sweep_written_by_the_sweep_code_exports(tmp_path: Path) -> None:
    fake = _sender(fail={1})

    def send(spec: Any, context: Any) -> Any:
        # The api worker copies the planned offset onto each row.
        row = fake(spec, context)
        return replace(row, scheduled_offset_s=context.scheduled_offset_s)

    rate = build_points(request_rates=[200.0], seed=1)
    points = run_points(_run(tmp_path, send, points=rate))
    document = sweep_document(
        mode="api",
        load={},
        slo=None,
        request_plan={},
        workload={},
        points=points,
        planned_points=1,
        finished=True,
        started_at_utc=points[0]["load_context"]["started_at_utc"],
    )
    document = json.loads(json.dumps(document))
    trace = render_sweep_perfetto_proto(document)
    decoded = decode(trace.data)
    requests = slices(decoded.on(decoded.track_named("requests")))
    assert len(requests) == 4
    assert sum(1 for item in requests if (item[2].name or "").endswith("(failed)")) == 1
    assert trace.flows == 4  # open loop rows carry scheduled_offset_s
    rows = points[0]["requests"]
    lags = sorted(
        round((row["dispatched_offset_s"] - row["scheduled_offset_s"]) * 1e9)
        for row in rows
    )
    scheduled = decoded.on(decoded.track_named("scheduled dispatch"))
    begins = {
        event.terminating_flow_ids[0]: event.ts
        for event in decoded.events
        if event.terminating_flow_ids
    }
    drawn = sorted(begins[event.flow_ids[0]] - event.ts for event in scheduled)
    assert drawn == pytest.approx(lags, abs=1)


def test_malformed_sweep_is_refused() -> None:
    sweep = _sweep()
    del sweep["points"][1]["load_context"]
    with pytest.raises(ExportError, match="load_context"):
        render_sweep_perfetto_proto(sweep)


# --- CLI ---------------------------------------------------------------------------


def test_cli_writes_a_run_trace_and_leaves_json_export_alone(tmp_path: Path) -> None:
    # Its timing.total runs past ended_at; the window check uses ended_at, as
    # apply_gpu_energy does, so the two never disagree.
    record_path = write_run(tmp_path, run_in_window(), None)
    evidence = tmp_path / "energy.json"
    evidence.write_text(json.dumps(window_evidence()), encoding="utf-8")
    output = tmp_path / "out" / "run.pftrace"

    code, out, err = run_cli(
        [
            "export",
            "perfetto-proto",
            "--record",
            str(record_path),
            "--gpu-energy",
            str(evidence),
            "--output",
            str(output),
        ]
    )
    assert code == 0, err
    assert "Perfetto protobuf trace with 1 slices, 1 counter tracks and 0 flows" in out
    assert "GPU energy not used" not in out and "Not exported" not in out
    decoded = decode(output.read_bytes())
    assert decoded.track_named("GPU 0 power")
    assert not list(output.parent.glob(".*tmp*"))

    (tmp_path / "late").mkdir()
    late = write_run(tmp_path / "late", run_in_window(5), None)
    argv = ["export", "perfetto-proto", "--record", str(late)]
    code, out, err = run_cli(
        [*argv, "--gpu-energy", str(evidence), "--output", str(output)]
    )
    assert code == 0, err
    assert "GPU energy not used: the run" in out
    assert "Not exported: GPU power: the run is not inside" in out
    assert "with 1 slices, 0 counter tracks and 0 flows" in out
    assert not decode(output.read_bytes()).track_named("GPU 0 power")


def test_cli_exports_a_sweep_directory(tmp_path: Path) -> None:
    (tmp_path / "sweep.json").write_text(json.dumps(_sweep()), encoding="utf-8")
    output = tmp_path / "sweep.pftrace"
    argv = ["export", "perfetto-proto", "--sweep", str(tmp_path)]

    code, out, err = run_cli([*argv, "--output", str(output)])
    assert code == 0, err
    assert "with 6 slices, 1 counter tracks and 3 flows" in out
    assert "Not exported: 1 sent requests" in out
    assert len(decode(output.read_bytes()).track_named("requests")) == 3

    code, out, err = run_cli(
        [*argv, "--api-evidence", "x.json", "--output", str(output)]
    )
    assert code == 1 and "--api-evidence applies to --record" in err

    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "sweep.json").write_text(
        json.dumps({"kind": "llmtracefx.load_sweep_plan"}), encoding="utf-8"
    )
    code, out, err = run_cli(
        ["export", "perfetto-proto", "--sweep", str(plan), "--output", str(output)]
    )
    assert code == 1 and "not a llmtracefx.load_sweep document" in err


def test_cli_needs_exactly_one_source(tmp_path: Path) -> None:
    output = ["--output", str(tmp_path / "t.pftrace")]
    code, _, err = run_cli(["export", "perfetto-proto", *output])
    assert code == 2 and "one of the arguments --record --sweep" in err
    code, _, err = run_cli(
        ["export", "perfetto-proto", "--record", "r", "--sweep", "s", *output]
    )
    assert code == 2 and "not allowed with" in err


def test_record_mode_still_refuses_sweep_artifacts(tmp_path: Path) -> None:
    (tmp_path / "sweep.json").write_text(json.dumps(_sweep()), encoding="utf-8")
    code, _, err = run_cli(
        [
            "export",
            "perfetto-proto",
            "--record",
            str(tmp_path / "sweep.json"),
            "--output",
            str(tmp_path / "t.pftrace"),
        ]
    )
    assert code == 1 and "was refused" in err
