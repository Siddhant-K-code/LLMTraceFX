"""Render LLMTraceFX evidence as a native Perfetto protobuf trace.

The Chrome JSON export (``perfetto.py``) stays as the fallback. This writer
emits ``TracePacket`` / ``TrackEvent`` protobuf, which adds what JSON cannot
express well: counter tracks with units, async request slices that overlap
on merged tracks, and flow arrows.

Field numbers and semantics were checked against the Perfetto protos at
google/perfetto commit 1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d (v59.1):

* protos/perfetto/trace/trace.proto and trace_packet.proto
* protos/perfetto/trace/clock_snapshot.proto and common/builtin_clock.proto
* protos/perfetto/trace/track_event/track_event.proto
* protos/perfetto/trace/track_event/track_descriptor.proto
* protos/perfetto/trace/track_event/counter_descriptor.proto
* protos/perfetto/trace/track_event/debug_annotation.proto

The encoder is a few lines of wire format, so no protobuf runtime is needed.
All packets share one trusted sequence and use no interning.

Timestamps are nanoseconds from the earliest instant in the trace on the
default BOOTTIME trace clock. A ClockSnapshot maps that zero to the
wall-clock (REALTIME) instant it stands for. Nothing here reads a clock:
the same inputs always produce the same bytes.
"""

from __future__ import annotations

import hashlib
import heapq
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .trace_model import ExportError, TraceModel, TraceSpan, _epoch_ns

# TracePacket
_PACKET = 1  # Trace.packet
_TIMESTAMP = 8
_SEQUENCE_ID = 10
_TRACK_EVENT = 11
_SEQUENCE_FLAGS = 13
_CLOCK_SNAPSHOT = 6
_TRACK_DESCRIPTOR = 60
_FIRST_PACKET_ON_SEQUENCE = 87
_SEQ_INCREMENTAL_STATE_CLEARED = 1
# ClockSnapshot and BuiltinClock
_CLOCKS = 1
_CLOCK_ID = 1
_CLOCK_TIMESTAMP = 2
_PRIMARY_TRACE_CLOCK = 2
_REALTIME = 1
_BOOTTIME = 6
# TrackDescriptor
_UUID = 1
_TRACK_NAME = 2
_PARENT_UUID = 5
_COUNTER = 8
_CHILD_ORDERING = 11
_SIBLING_ORDER_RANK = 12
_DESCRIPTION = 14
_CHILD_ORDERING_EXPLICIT = 3
# CounterDescriptor
_UNIT = 3
_UNIT_NAME = 6
UNIT_COUNT = 2
# TrackEvent
_DEBUG_ANNOTATIONS = 4
_TYPE = 9
_TRACK_UUID = 11
_CATEGORIES = 22
_EVENT_NAME = 23
_COUNTER_VALUE = 30
_DOUBLE_COUNTER_VALUE = 44
_FLOW_IDS = 47
_TERMINATING_FLOW_IDS = 48
SLICE_BEGIN = 1
SLICE_END = 2
INSTANT = 3
COUNTER = 4
# DebugAnnotation
_ANNOTATION_NAME = 10
_BOOL_VALUE = 2
_UINT_VALUE = 3
_INT_VALUE = 4
_DOUBLE_VALUE = 5
_STRING_VALUE = 6
_ARRAY_VALUES = 12

SEQUENCE_ID = 1
_INT64_MAX = (1 << 63) - 1
_UINT64_LIMIT = 1 << 64

POWER_ALIGNMENT = (
    "Each sample is placed at the evidence started_at plus its offset. The "
    "offsets are host monotonic time from the start of the window, so the "
    "wall-clock placement is an alignment assumption."
)


def _varint(value: int) -> bytes:
    if value < 0:
        value += _UINT64_LIMIT
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _tag(number: int, wire_type: int) -> bytes:
    return _varint(number << 3 | wire_type)


def _uint(number: int, value: int) -> bytes:
    return _tag(number, 0) + _varint(value)


def _bytes(number: int, value: bytes) -> bytes:
    return _tag(number, 2) + _varint(len(value)) + value


def _string(number: int, value: str) -> bytes:
    return _bytes(number, value.encode("utf-8"))


def _double(number: int, value: float) -> bytes:
    return _tag(number, 1) + struct.pack("<d", value)


def _fixed64(number: int, value: int) -> bytes:
    return _tag(number, 1) + struct.pack("<Q", value)


def _uuid(*parts: str) -> int:
    digest = hashlib.sha256("\x1f".join(("llmtracefx", *parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") or 1


def _annotation_value(value: Any) -> bytes | None:
    if isinstance(value, bool):
        return _uint(_BOOL_VALUE, int(value))
    if isinstance(value, int):
        if -_INT64_MAX - 1 <= value <= _INT64_MAX:
            return _uint(_INT_VALUE, value)
        if 0 <= value < _UINT64_LIMIT:
            return _uint(_UINT_VALUE, value)
        return _string(_STRING_VALUE, str(value))
    if isinstance(value, float):
        return _double(_DOUBLE_VALUE, value)
    if isinstance(value, str):
        return _string(_STRING_VALUE, value)
    if isinstance(value, list | tuple):
        items = [_annotation_value(item) for item in value]
        return b"".join(
            _bytes(_ARRAY_VALUES, item) for item in items if item is not None
        )
    return None


def _annotations(values: Mapping[str, Any]) -> bytes:
    out = bytearray()
    for key in sorted(values):
        encoded = _annotation_value(values[key])
        if encoded is not None:
            out += _bytes(_DEBUG_ANNOTATIONS, _string(_ANNOTATION_NAME, key) + encoded)
    return bytes(out)


@dataclass(frozen=True)
class _Track:
    uuid: int
    name: str
    parent: int | None = None
    description: str | None = None
    rank: int | None = None
    counter_unit: int | None = None
    counter_unit_name: str | None = None
    is_counter: bool = False
    explicit_children: bool = False

    def encode(self) -> bytes:
        body = _uint(_UUID, self.uuid) + _string(_TRACK_NAME, self.name)
        if self.parent is not None:
            body += _uint(_PARENT_UUID, self.parent)
        if self.is_counter:
            counter = b""
            if self.counter_unit is not None:
                counter += _uint(_UNIT, self.counter_unit)
            if self.counter_unit_name is not None:
                counter += _string(_UNIT_NAME, self.counter_unit_name)
            body += _bytes(_COUNTER, counter)
        if self.explicit_children:
            body += _uint(_CHILD_ORDERING, _CHILD_ORDERING_EXPLICIT)
        if self.rank is not None:
            body += _uint(_SIBLING_ORDER_RANK, self.rank)
        if self.description is not None:
            body += _string(_DESCRIPTION, self.description)
        return body


@dataclass(frozen=True)
class _Event:
    ts: int
    track: int
    type: int
    name: str | None = None
    categories: tuple[str, ...] = ()
    annotations: Mapping[str, Any] | None = None
    counter: int | float | None = None
    flow_ids: tuple[int, ...] = ()
    terminating_flow_ids: tuple[int, ...] = ()

    def encode(self) -> bytes:
        body = _uint(_TYPE, self.type) + _uint(_TRACK_UUID, self.track)
        for category in self.categories:
            body += _string(_CATEGORIES, category)
        if self.name is not None:
            body += _string(_EVENT_NAME, self.name)
        if self.annotations:
            body += _annotations(self.annotations)
        if isinstance(self.counter, float):
            body += _double(_DOUBLE_COUNTER_VALUE, self.counter)
        elif self.counter is not None:
            body += _uint(_COUNTER_VALUE, self.counter)
        for flow in self.flow_ids:
            body += _fixed64(_FLOW_IDS, flow)
        for flow in self.terminating_flow_ids:
            body += _fixed64(_TERMINATING_FLOW_IDS, flow)
        return body


@dataclass(frozen=True)
class PerfettoProtoTrace:
    """Encoded trace bytes and what they contain."""

    data: bytes
    slices: int
    counter_tracks: int
    flows: int
    notes: tuple[str, ...] = ()


@dataclass
class _Builder:
    """Tracks and events in epoch ns; times become relative on encode."""

    origin_ns: int
    tracks: list[_Track] = field(default_factory=list)
    events: dict[int, list[_Event]] = field(default_factory=dict)
    slices: int = 0
    flows: int = 0
    notes: list[str] = field(default_factory=list)

    def track(self, track: _Track) -> int:
        self.tracks.append(track)
        self.events.setdefault(track.uuid, [])
        return track.uuid

    def add(self, event: _Event) -> None:
        lane = self.events[event.track]
        if lane and lane[-1].ts > event.ts:
            raise ExportError("events on a track are not in time order")
        lane.append(event)
        if event.type == SLICE_BEGIN:
            self.slices += 1

    def counter_series(
        self, track: int, points: Iterable[tuple[int, int | float]]
    ) -> None:
        for ts, value in sorted(points, key=lambda point: point[0]):
            self.add(_Event(ts=ts, track=track, type=COUNTER, counter=value))

    def encode(self) -> PerfettoProtoTrace:
        # Timestamps must not be negative, so the origin moves to the earliest
        # event when malformed offsets put one before the run or sweep start.
        origin = min(
            [self.origin_ns, *(lane[0].ts for lane in self.events.values() if lane)]
        )
        packets = [self._clock_snapshot(origin)]
        packets.extend(
            self._packet(_bytes(_TRACK_DESCRIPTOR, track.encode()))
            for track in self.tracks
        )
        for event in heapq.merge(*self.events.values(), key=lambda e: e.ts):
            packets.append(
                self._packet(
                    _uint(_TIMESTAMP, event.ts - origin)
                    + _bytes(_TRACK_EVENT, event.encode())
                )
            )
        return PerfettoProtoTrace(
            data=b"".join(_bytes(_PACKET, packet) for packet in packets),
            slices=self.slices,
            counter_tracks=sum(1 for track in self.tracks if track.is_counter),
            flows=self.flows,
            notes=tuple(self.notes),
        )

    @staticmethod
    def _packet(body: bytes) -> bytes:
        return body + _uint(_SEQUENCE_ID, SEQUENCE_ID)

    def _clock_snapshot(self, origin_ns: int) -> bytes:
        clocks = _bytes(
            _CLOCKS, _uint(_CLOCK_ID, _BOOTTIME) + _uint(_CLOCK_TIMESTAMP, 0)
        ) + _bytes(
            _CLOCKS,
            _uint(_CLOCK_ID, _REALTIME) + _uint(_CLOCK_TIMESTAMP, origin_ns),
        )
        snapshot = clocks + _uint(_PRIMARY_TRACE_CLOCK, _BOOTTIME)
        return self._packet(
            _uint(_TIMESTAMP, 0)
            + _bytes(_CLOCK_SNAPSHOT, snapshot)
            + _uint(_SEQUENCE_FLAGS, _SEQ_INCREMENTAL_STATE_CLEARED)
            + _uint(_FIRST_PACKET_ON_SEQUENCE, 1)
        )


@dataclass
class _Lane:
    uuid: int
    stack: list[tuple[int, int]] = field(default_factory=list)
    """(end_ns, owner index) of open slices, innermost last."""


def _close_until(builder: _Builder, lane: _Lane, start_ns: int | None) -> None:
    while lane.stack and (start_ns is None or lane.stack[-1][0] <= start_ns):
        end, _ = lane.stack.pop()
        builder.add(_Event(ts=end, track=lane.uuid, type=SLICE_END))


@dataclass(frozen=True)
class _Slice:
    start_ns: int
    end_ns: int
    name: str
    categories: tuple[str, ...]
    annotations: Mapping[str, Any]
    terminating_flow_ids: tuple[int, ...] = ()
    instants: tuple[tuple[int, str, Mapping[str, Any]], ...] = ()


def _lay_out(
    builder: _Builder,
    slices: Sequence[_Slice],
    new_lane: Any,
    *,
    nest: bool,
) -> int:
    """Put slices on same-named sibling tracks so that each track nests.

    With ``nest`` a slice inside an open slice becomes its child, as the
    span tree does. Without it, a lane only takes a slice once its previous
    one has ended, so overlapping requests sit side by side instead of
    looking like parent and child. Returns how many lanes were used.
    """
    lanes: list[_Lane] = []
    order = sorted(
        range(len(slices)), key=lambda i: (slices[i].start_ns, -slices[i].end_ns)
    )
    for index in order:
        item = slices[index]
        for lane in lanes:
            _close_until(builder, lane, item.start_ns)
        chosen = None
        for lane in lanes:
            if not lane.stack or (nest and item.end_ns <= lane.stack[-1][0]):
                chosen = lane
                break
        if chosen is None:
            chosen = _Lane(uuid=new_lane(len(lanes)))
            lanes.append(chosen)
        builder.add(
            _Event(
                ts=item.start_ns,
                track=chosen.uuid,
                type=SLICE_BEGIN,
                name=item.name,
                categories=item.categories,
                annotations=item.annotations,
                terminating_flow_ids=item.terminating_flow_ids,
            )
        )
        for when, name, values in item.instants:
            builder.add(
                _Event(
                    ts=when,
                    track=chosen.uuid,
                    type=INSTANT,
                    name=name,
                    categories=item.categories,
                    annotations=values,
                )
            )
        chosen.stack.append((item.end_ns, index))
    for lane in lanes:
        _close_until(builder, lane, None)
    return len(lanes)


def _power_series(
    evidence: Mapping[str, Any],
) -> tuple[list[tuple[str, str, list[tuple[int, float]]]], list[str]]:
    """Per-device (name, description, [(epoch_ns, watts)]) and notes."""
    started = evidence.get("started_at")
    devices = evidence.get("devices")
    if not isinstance(started, str) or not isinstance(devices, list):
        raise ExportError("GPU energy evidence has no started_at or devices")
    window_ns = _epoch_ns(started)
    series: list[tuple[str, str, list[tuple[int, float]]]] = []
    notes: list[str] = []
    for position, device in enumerate(devices):
        if not isinstance(device, Mapping):
            raise ExportError(f"GPU energy devices[{position}] is not an object")
        index = device.get("index", position)
        label = f"GPU {index} power"
        samples = device.get("power_samples")
        if not isinstance(samples, Mapping) or not samples.get("values"):
            notes.append(f"{label}: the evidence has no power samples")
            continue
        columns = samples.get("columns")
        if not isinstance(columns, list):
            raise ExportError(f"{label}: power_samples.columns is not a list")
        if "power_mw" in columns:
            power_at, scale = columns.index("power_mw"), 0.001
        elif "power_w" in columns:
            power_at, scale = columns.index("power_w"), 1.0
        else:
            raise ExportError(f"{label}: no power_mw or power_w column in {columns}")
        if "offset_ms" in columns:
            offset_at, placement = columns.index("offset_ms"), "the reading"
        elif "scrape_end_offset_ms" in columns:
            offset_at = columns.index("scrape_end_offset_ms")
            placement = "the end of the exporter scrape that returned it"
        else:
            raise ExportError(f"{label}: no offset column in {columns}")
        points: list[tuple[int, float]] = []
        for row in samples["values"]:
            if not isinstance(row, list) or len(row) != len(columns):
                raise ExportError(f"{label}: a power sample does not match its columns")
            offset, power = row[offset_at], row[power_at]
            if isinstance(offset, bool) or not isinstance(offset, int | float):
                raise ExportError(f"{label}: a sample offset is not a number")
            if isinstance(power, bool) or not isinstance(power, int | float):
                raise ExportError(f"{label}: a power reading is not a number")
            points.append((window_ns + round(offset * 1_000_000), float(power) * scale))
        description = (
            f"{device.get('name', 'unknown device')}; "
            f"{samples.get('source', evidence.get('source', 'unknown source'))} "
            f"power samples ({samples.get('provenance', 'unlabelled')}), timed at "
            f"{placement}. {POWER_ALIGNMENT}"
        )
        series.append((label, description, points))
    return series, notes


def _power_window(
    evidence: Mapping[str, Any], drawn: tuple[int, int], what: str
) -> str | None:
    """Why the samples are left out, or None when the window brackets ``drawn``."""
    started, ended = evidence.get("started_at"), evidence.get("ended_at")
    if not isinstance(started, str) or not isinstance(ended, str):
        raise ExportError("GPU energy evidence has no started_at or ended_at")
    if drawn[0] < _epoch_ns(started) or drawn[1] > _epoch_ns(ended):
        return (
            f"GPU power: the {what} is not inside the evidence window "
            f"({started} to {ended}), so its samples are not drawn"
        )
    return None


def _add_power(
    builder: _Builder,
    parent: int,
    rank: int,
    seed: str,
    evidence: Mapping[str, Any],
    drawn: tuple[int, int],
    what: str,
) -> int:
    refused = _power_window(evidence, drawn, what)
    if refused is not None:
        builder.notes.append(refused)
        return 0
    series, notes = _power_series(evidence)
    builder.notes.extend(notes)
    for offset, (name, description, points) in enumerate(series):
        track = builder.track(
            _Track(
                uuid=_uuid(seed, "power", name),
                name=name,
                parent=parent,
                description=description,
                rank=rank + offset,
                is_counter=True,
                counter_unit_name="W",
            )
        )
        builder.counter_series(track, points)
    return len(series)


def _span_slice(span: TraceSpan) -> _Slice:
    annotations: dict[str, Any] = dict(span.attributes)
    if span.error_message is not None:
        annotations["error.message"] = span.error_message
    return _Slice(
        start_ns=span.start_ns,
        end_ns=max(span.start_ns, span.end_ns),
        name=span.name,
        categories=(
            "llmtracefx.root" if span.parent_key is None else "llmtracefx.phase",
        ),
        annotations=annotations,
    )


def render_perfetto_proto(
    model: TraceModel,
    *,
    gpu_energy: Mapping[str, Any] | None = None,
    run_window: tuple[str, str] | None = None,
) -> PerfettoProtoTrace:
    """One run: its span tree, SSE instants, output and GPU power counters.

    ``run_window`` is the record's ``started_at`` and ``ended_at``. When given,
    power is drawn only if the evidence window holds it, the same rule
    ``apply_gpu_energy`` uses; otherwise the trace root's bounds are used.
    """
    builder = _Builder(origin_ns=model.root.start_ns)
    seed = f"run:{model.run_id}"
    root = builder.track(
        _Track(
            uuid=_uuid(seed, "root"),
            name=f"llmtracefx {model.run_id}",
            description=(
                f"Run started at {model.started_at}. Each phase span records how "
                "it was placed in llmtracefx.span.placement."
            ),
            explicit_children=True,
        )
    )
    _lay_out(
        builder,
        [_span_slice(span) for span in model.spans],
        lambda lane: builder.track(
            _Track(
                uuid=_uuid(seed, "spans", str(lane)),
                name="spans",
                parent=root,
                rank=0,
            )
        ),
        nest=True,
    )
    if model.root.events:
        sse = builder.track(
            _Track(
                uuid=_uuid(seed, "sse"),
                name="SSE events",
                parent=root,
                rank=1,
                description="Server-sent events as the client received them.",
            )
        )
        output = builder.track(
            _Track(
                uuid=_uuid(seed, "output"),
                name="output characters (cumulative)",
                parent=root,
                rank=2,
                description=(
                    "Running total of content and reasoning characters the "
                    "client received."
                ),
                is_counter=True,
                counter_unit=UNIT_COUNT,
                counter_unit_name="characters",
            )
        )
        cumulative = 0
        for event in sorted(model.root.events, key=lambda item: item.time_ns):
            kind = event.attributes.get("llmtracefx.sse.kind")
            builder.add(
                _Event(
                    ts=event.time_ns,
                    track=sse,
                    type=INSTANT,
                    name=str(kind if kind is not None else event.name),
                    categories=("llmtracefx.sse",),
                    annotations=event.attributes,
                )
            )
            characters = event.attributes.get("llmtracefx.sse.characters")
            if isinstance(characters, int) and kind in ("content", "reasoning"):
                cumulative += characters
                builder.add(
                    _Event(
                        ts=event.time_ns,
                        track=output,
                        type=COUNTER,
                        counter=cumulative,
                    )
                )
    if gpu_energy is not None:
        if run_window is not None:
            run = (_epoch_ns(run_window[0]), _epoch_ns(run_window[1]))
        else:
            run = (model.root.start_ns, max(model.root.start_ns, model.root.end_ns))
        _add_power(builder, root, 3, seed, gpu_energy, run, "run")
    return builder.encode()


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ExportError(f"{name} must be an object")
    return value


def _offset(row: Mapping[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ExportError(f"request {row.get('index')} {key} is not a number")
    return float(value)


def _s_to_ns(seconds: float) -> int:
    return round(seconds * 1_000_000_000)


def _scalars(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    return {
        f"{prefix}{key}": value
        for key, value in values.items()
        if isinstance(value, str | bool | int | float)
    }


def render_sweep_perfetto_proto(
    sweep: Mapping[str, Any], *, gpu_energy: Mapping[str, Any] | None = None
) -> PerfettoProtoTrace:
    """A load sweep: points, every request, dispatch lag flows and in-flight.

    Request times are each point's ``load_context.started_at_utc`` plus the
    row's dispatcher offsets, so points line up on one wall-clock timeline.
    """
    started = sweep.get("started_at_utc")
    points = sweep.get("points")
    if not isinstance(started, str) or not isinstance(points, list):
        raise ExportError("the sweep has no started_at_utc or points")
    point_starts: list[int] = []
    for position, raw in enumerate(points):
        point = _mapping(raw, f"points[{position}]")
        context = _mapping(
            point.get("load_context"), f"points[{position}].load_context"
        )
        point_start = context.get("started_at_utc")
        if not isinstance(point_start, str):
            raise ExportError(f"points[{position}] has no load_context.started_at_utc")
        point_starts.append(_epoch_ns(point_start))
    origin = min([_epoch_ns(started), *point_starts])
    builder = _Builder(origin_ns=origin)
    last = max([origin, *point_starts])
    seed = f"sweep:{started}"
    root = builder.track(
        _Track(
            uuid=_uuid(seed, "root"),
            name=f"llmtracefx sweep {started}",
            description=(
                "Request times are each point's load_context.started_at_utc plus "
                "the dispatcher offsets in its rows (measured_wall_clock)."
            ),
            explicit_children=True,
        )
    )
    scheduler = builder.track(
        _Track(
            uuid=_uuid(seed, "scheduler"),
            name="scheduled dispatch",
            parent=root,
            rank=1,
            description=(
                "When the load policy planned each request (scheduled_offset_s, "
                "derived). A flow arrow joins it to the request's actual dispatch, "
                "so its length is the client-side dispatch lag."
            ),
        )
    )
    in_flight = builder.track(
        _Track(
            uuid=_uuid(seed, "in-flight"),
            name="requests in flight",
            parent=root,
            rank=3,
            description=(
                "Derived from dispatched_offset_s and completed_offset_s. Requests "
                "without both offsets are left out."
            ),
            is_counter=True,
            counter_unit=UNIT_COUNT,
            counter_unit_name="requests",
        )
    )
    point_slices: list[_Slice] = []
    request_slices: list[_Slice] = []
    scheduled: list[tuple[int, int, str, Mapping[str, Any]]] = []
    changes: list[tuple[int, int]] = []
    undrawn = 0
    for position, (raw, point_start) in enumerate(
        zip(points, point_starts, strict=True)
    ):
        point = _mapping(raw, f"points[{position}]")
        label = str(point.get("label", f"point {position}"))
        rows = point.get("requests", [])
        if not isinstance(rows, list):
            raise ExportError(f"points[{position}].requests must be a list")
        point_end = point_start
        window = _mapping(point.get("scheduling", {}), "scheduling").get(
            "window_seconds"
        )
        if isinstance(window, int | float) and not isinstance(window, bool):
            point_end = point_start + _s_to_ns(float(window))
        for raw_row in rows:
            row = _mapping(raw_row, f"points[{position}].requests[]")
            if not row.get("sent"):
                continue
            dispatched = _offset(row, "dispatched_offset_s")
            completed = _offset(row, "completed_offset_s")
            if dispatched is None or completed is None:
                undrawn += 1
                continue
            begin = point_start + _s_to_ns(dispatched)
            end = max(begin, point_start + _s_to_ns(completed))
            point_end = max(point_end, end)
            last = max(last, end)
            changes.extend(((begin, 1), (end, -1)))
            annotations = {"point": label, **_scalars(row)}
            flows: tuple[int, ...] = ()
            planned = _offset(row, "scheduled_offset_s")
            if planned is not None:
                flow = _uuid(seed, "flow", str(position), str(row.get("index")))
                flows = (flow,)
                scheduled.append((point_start + _s_to_ns(planned), flow, label, row))
            instants: tuple[tuple[int, str, Mapping[str, Any]], ...] = ()
            ttft = _offset(row, "ttft_ms")
            if ttft is not None and begin + round(ttft * 1_000_000) <= end:
                instants = (
                    (
                        begin + round(ttft * 1_000_000),
                        "first token",
                        {"ttft_ms": ttft, "ttft_source": row.get("ttft_source")},
                    ),
                )
            failed = row.get("success") is not True
            request_slices.append(
                _Slice(
                    start_ns=begin,
                    end_ns=end,
                    name=f"request {row.get('index')}"
                    + (" (failed)" if failed else ""),
                    categories=("llmtracefx.request",),
                    annotations=annotations,
                    terminating_flow_ids=flows,
                    instants=instants,
                )
            )
        point_slices.append(
            _Slice(
                start_ns=point_start,
                end_ns=point_end,
                name=label,
                categories=("llmtracefx.sweep_point",),
                annotations={
                    **_scalars(point),
                    **_scalars(_mapping(point.get("counts", {}), "counts"), "counts."),
                    "started_at_utc": _mapping(point["load_context"], "load_context")[
                        "started_at_utc"
                    ],
                },
            )
        )
    _lay_out(
        builder,
        point_slices,
        lambda lane: builder.track(
            _Track(
                uuid=_uuid(seed, "points", str(lane)),
                name="points",
                parent=root,
                rank=0,
            )
        ),
        nest=False,
    )
    for when, flow, label, row in sorted(scheduled, key=lambda item: item[0]):
        builder.add(
            _Event(
                ts=when,
                track=scheduler,
                type=INSTANT,
                name=f"scheduled {row.get('index')}",
                categories=("llmtracefx.scheduler",),
                annotations={"point": label, "index": row.get("index")},
                flow_ids=(flow,),
            )
        )
        builder.flows += 1
    _lay_out(
        builder,
        request_slices,
        lambda lane: builder.track(
            _Track(
                uuid=_uuid(seed, "requests", str(lane)),
                name="requests",
                parent=root,
                rank=2,
            )
        ),
        nest=False,
    )
    level = 0
    series: list[tuple[int, int]] = []
    for when, delta in sorted(changes):
        level += delta
        if series and series[-1][0] == when:
            series[-1] = (when, level)
        else:
            series.append((when, level))
    builder.counter_series(in_flight, series)
    if undrawn:
        builder.notes.append(
            f"{undrawn} sent requests have no dispatch or completion offset and "
            "are not drawn"
        )
    if gpu_energy is not None:
        _add_power(builder, root, 4, seed, gpu_energy, (origin, last), "sweep")
    return builder.encode()
