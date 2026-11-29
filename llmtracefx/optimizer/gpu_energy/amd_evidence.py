"""Turn one amdsmi window into labelled evidence.

``energy`` is the sum of per step deltas of the amdsmi energy accumulator
between consecutive successful polls, times the resolution the library
reported. It is labelled ``measured_native``. ``average_power`` divides it
by the span of the driver timestamps attached to the first and last
reads.

The accumulator is returned as a uint64, but some ASICs keep a 32 bit
firmware counter. A step whose end is below its start is accepted as one
32 bit wrap only when both reads fit in 32 bits and the power the wrap
implies over that step stays under a stated bound. Anything else is
refused as ``counter_reset``. A step long enough that the bound allows a
whole 32 bit wrap inside it is refused too, because the wrap would be
invisible.

When a value cannot be computed honestly it is left ``null`` with a reason.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from ..instruments.commands import redact_argv
from ..schema import MetricProvenance
from .amd_capability import AmdDeviceCapability
from .amd_smi import ENERGY_COUNT_CALL, PROCESS_LIST_CALL
from .amd_window import AmdDeviceReadings, AmdWindowRecord, EnergyPoll
from .evidence import (
    EVIDENCE_KIND,
    EVIDENCE_SCHEMA_VERSION,
    HIGHLIGHT_KEYS,
    _measurement,
    _ms,
    _totals,
    attribute_processes,
)

#: Width assumed for the firmware counter when a step goes backwards.
COUNTER_WRAP_BITS = 32
_WRAP = 1 << COUNTER_WRAP_BITS
#: Wrap power bound when the power cap is unknown, in watts.
DEFAULT_WRAP_POWER_BOUND_W = 3000.0
#: Wrap power bound as a multiple of the power cap.
WRAP_POWER_CAP_FACTOR = 2.0

UTILIZATION_GAP = (
    "amdsmi has no per process samples between process lists, so a process "
    "that used the GPU and exited between two checks is not seen"
)

NOTES = (
    "Energy and power are device wide. They include idle power and the "
    "command's own start up and shut down, not only inference.",
    "Energy is the amdsmi_get_energy_count accumulator times the "
    "counter_resolution the library reports. ROCm SMI hard-codes that "
    "resolution as 15.3 microjoules per count for every ASIC, while the "
    "kernel documents the unit as 2^-16 J (about 15.259 microjoules), so "
    "the energy may read about 0.27 percent high.",
    "The accumulator is a uint64 in the API, but its firmware width "
    "depends on the ASIC. A backward step is accepted as one 32 bit wrap "
    "only under the recorded power bound; energy_counter.wrap_check says "
    "how it was decided.",
    "amdsmi_get_energy_count is supported on Linux bare metal only, not "
    "in a VM guest.",
    "Processes are listed once per poll with amdsmi_get_gpu_process_list. "
    "A process that used the GPU and exited between two lists is missed.",
    "No power samples are taken. average_power is derived from the energy "
    "and the driver timestamps of the first and last reads.",
)


def _power_bound(capability: AmdDeviceCapability) -> tuple[float, str]:
    if capability.power_cap_w is not None and capability.power_cap_w > 0:
        return capability.power_cap_w * WRAP_POWER_CAP_FACTOR, "twice_power_cap"
    return DEFAULT_WRAP_POWER_BOUND_W, "default_without_power_cap"


def _step_seconds(a: EnergyPoll, b: EnergyPoll) -> float:
    if b.timestamp_ns > a.timestamp_ns:
        return (b.timestamp_ns - a.timestamp_ns) / 1e9
    return max(b.offset_ms - a.offset_ms, 0.0) / 1000.0


def _counts(
    polls: Sequence[EnergyPoll], resolution_uj: float, bound_w: float
) -> tuple[int | None, int, str | None]:
    """Return ``(counts, wraps, refused_reason)`` over consecutive polls."""
    wrap_joules = _WRAP * resolution_uj / 1e6
    total = 0
    wraps = 0
    for a, b in pairwise(polls):
        seconds = _step_seconds(a, b)
        narrow = a.accumulator < _WRAP and b.accumulator < _WRAP
        if narrow and seconds * bound_w >= wrap_joules:
            return None, wraps, "step_could_hide_wrap"
        delta = b.accumulator - a.accumulator
        if delta >= 0:
            total += delta
            continue
        if not narrow:
            return None, wraps, "counter_reset"
        wrapped = _WRAP - a.accumulator + b.accumulator
        if seconds <= 0 or wrapped * resolution_uj / 1e6 / seconds > bound_w:
            return None, wraps, "counter_reset"
        total += wrapped
        wraps += 1
    return total, wraps, None


def _energy(
    readings: AmdDeviceReadings, bound_w: float
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None, int]:
    """Return ``(energy, average_power, refused_reason, wraps)``."""
    for error in (readings.start_error, readings.end_error):
        if error is not None:
            return None, None, f"counter_{error}", 0
    polls = readings.polls
    if len(polls) < 2:
        return None, None, "counter_not_read", 0
    if readings.capped:
        return None, None, "sample_cap_reached", 0
    resolutions = {poll.resolution_uj for poll in polls}
    if len(resolutions) != 1:
        return None, None, "resolution_changed", 0
    resolution_uj = resolutions.pop()
    if not resolution_uj > 0:
        return None, None, "no_counter_resolution", 0
    counts, wraps, refused = _counts(polls, resolution_uj, bound_w)
    if refused is not None or counts is None:
        return None, None, refused, wraps
    if counts == 0:
        return None, None, "stale_counter", wraps
    joules = counts * resolution_uj / 1e6
    energy = _measurement(
        joules,
        "J",
        MetricProvenance.MEASURED_NATIVE,
        "energy_accumulator_delta_times_resolution",
    )
    first, last = polls[0], polls[-1]
    # Two reads can return the same cached metrics table, so equal driver
    # timestamps are fine as long as they never go backwards.
    monotonic = all(b.timestamp_ns >= a.timestamp_ns for a, b in pairwise(polls))
    if monotonic and last.timestamp_ns > first.timestamp_ns:
        seconds = (last.timestamp_ns - first.timestamp_ns) / 1e9
        method = "energy_over_driver_timestamp_span"
    else:
        seconds = (last.offset_ms - first.offset_ms) / 1000.0
        method = "energy_over_counter_read_interval"
    if seconds <= 0:
        return energy, None, None, wraps
    power = _measurement(joules / seconds, "W", MetricProvenance.DERIVED, method)
    return energy, power, None, wraps


def _counter(
    readings: AmdDeviceReadings, bound_w: float, basis: str, wraps: int
) -> dict[str, Any]:
    polls = readings.polls
    resolutions = sorted({poll.resolution_uj for poll in polls})
    return {
        "source": ENERGY_COUNT_CALL,
        "unit": "counts",
        "resolution_uj": resolutions[0] if len(resolutions) == 1 else None,
        "start_error": readings.start_error,
        "end_error": readings.end_error,
        "poll_errors": dict(sorted(readings.poll_errors.items())),
        "count": len(polls),
        "capped": readings.capped,
        "wraps": wraps,
        "wrap_check": {
            "assumed_counter_bits": COUNTER_WRAP_BITS,
            "power_bound_w": bound_w,
            "basis": basis,
        },
        "columns": ["offset_ms", "accumulator", "driver_timestamp_ns"],
        "provenance": MetricProvenance.MEASURED_NATIVE.value,
        "values": [
            [_ms(poll.offset_ms), poll.accumulator, poll.timestamp_ns]
            for poll in polls
        ],
    }


def _device_entry(
    capability: AmdDeviceCapability, readings: AmdDeviceReadings
) -> dict[str, Any]:
    bound_w, basis = _power_bound(capability)
    energy, average_power, refused, wraps = _energy(readings, bound_w)
    return {
        "index": capability.index,
        "name": capability.name,
        "uuid_sha256": capability.uuid_sha256,
        "mig_enabled": None,
        "compute_partition": capability.compute_partition,
        "power_cap_w": capability.power_cap_w,
        "energy_counter": _counter(readings, bound_w, basis, wraps),
        "energy": energy,
        "average_power": average_power,
        "energy_refused_reason": refused,
        "sampled_power_mean": None,
        "sampled_power_max": None,
        "sampled_power_integral": None,
        "sampled_power_refused_reason": "not_sampled_by_source",
        "power_samples": None,
        "process_utilization": None,
    }


def _attribution(
    record: AmdWindowRecord,
    devices: Sequence[AmdDeviceCapability],
    *,
    assume_isolated: bool,
    gpu_pids: Sequence[int],
) -> dict[str, Any]:
    partitioned = [device for device in devices if device.shares_device]
    shared = None
    if partitioned:
        modes = ", ".join(
            f"GPU {device.index} is {device.compute_partition}"
            for device in partitioned
        )
        shared = (
            f"compute partitioning is enabled ({modes}), so other partitions "
            "share the device wide readings"
        )
    return attribute_processes(
        record.processes,
        record.allowed_roots,
        lister="amdsmi",
        shared_devices=shared,
        utilization_source=None,
        utilization_gap=UTILIZATION_GAP,
        assume_isolated=assume_isolated,
        gpu_pids=gpu_pids,
    )


def build_amdsmi_evidence(
    record: AmdWindowRecord,
    devices: Sequence[AmdDeviceCapability],
    *,
    versions: dict[str, str | None],
    argv: Sequence[str],
    started_at: str,
    ended_at: str,
    assume_isolated: bool = False,
    gpu_pids: Sequence[int] = (),
) -> dict[str, Any]:
    by_index = {readings.index: readings for readings in record.devices}
    entries = [_device_entry(device, by_index[device.index]) for device in devices]
    totals = _totals(entries)
    attribution = _attribution(
        record, devices, assume_isolated=assume_isolated, gpu_pids=gpu_pids
    )

    withheld: str | None = None
    if not attribution["attributable"]:
        withheld = attribution["reason"]
    elif record.exit_code != 0:
        withheld = f"the command exited with code {record.exit_code}"
    highlights: dict[str, Any] = {}
    if withheld is None:
        for key, total in HIGHLIGHT_KEYS:
            if totals[total] is not None:
                highlights[key] = totals[total]

    return {
        "kind": EVIDENCE_KIND,
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "scope": "device_wide_window",
        "source": "amdsmi",
        "collector": {"name": "amdsmi", **versions},
        "started_at": started_at,
        "ended_at": ended_at,
        "window": _measurement(
            _ms(record.window_ms),
            "ms",
            MetricProvenance.MEASURED_WALL_CLOCK,
            "host_monotonic_clock",
        ),
        "command": {
            "argv": list(redact_argv(argv)),
            "pid": record.child_pid,
            "exit_code": record.exit_code,
        },
        "power_sampling": {
            "source": ENERGY_COUNT_CALL,
            "process_listing": PROCESS_LIST_CALL,
            "interval_ms": record.interval_ms,
            "max_samples_per_device": record.max_samples,
        },
        "devices": entries,
        "totals": totals,
        "attribution": attribution,
        "highlights": highlights,
        "highlights_withheld_reason": withheld,
        "notes": list(NOTES),
    }
