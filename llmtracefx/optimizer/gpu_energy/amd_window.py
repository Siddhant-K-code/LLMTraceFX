"""Run one command while polling the amdsmi energy accumulator.

Same loop shape as :mod:`.window`: start reads and a process check, then
the child, then one energy poll and one process check per tick, then a
final poll, a final check and the end reads. Every side effect is
injected. Every successful poll is kept, because summing per step deltas
is what lets :mod:`.amd_evidence` detect and account for a counter wrap.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .amd_smi import AmdsmiBackend
from .nvml import NvmlCallError
from .window import (
    DEFAULT_INTERVAL_MS,
    DEFAULT_MAX_SAMPLES,
    SEEN_BY_PROCESS_LIST,
    ChildProcess,
    ProcessChecks,
    ProcessTable,
    _stop,
    default_launcher,
    default_process_table,
    observe_process,
)


@dataclass(frozen=True)
class EnergyPoll:
    offset_ms: float
    accumulator: int
    resolution_uj: float
    timestamp_ns: int


@dataclass
class AmdDeviceReadings:
    index: int
    polls: list[EnergyPoll] = field(default_factory=list)
    start_error: str | None = None
    end_error: str | None = None
    poll_errors: dict[str, int] = field(default_factory=dict)
    #: Set when ``max_samples`` polls were kept. Later polls replace the last.
    capped: bool = False


@dataclass
class AmdWindowRecord:
    devices: list[AmdDeviceReadings]
    processes: ProcessChecks
    interval_ms: float
    max_samples: int
    window_ms: float
    child_pid: int
    exit_code: int
    allowed_roots: frozenset[int]


class _AmdRecorder:
    def __init__(
        self,
        backend: AmdsmiBackend,
        devices: Sequence[int],
        *,
        max_samples: int,
        clock: Callable[[], float],
        process_table: ProcessTable,
        gpu_pids: Sequence[int],
    ) -> None:
        self.backend = backend
        self.readings = [AmdDeviceReadings(index) for index in devices]
        self.processes = ProcessChecks()
        self.max_samples = max_samples
        self.clock = clock
        self.process_table = process_table
        self.roots = frozenset(gpu_pids)
        self.t0 = clock()

    def offset_ms(self) -> float:
        return (self.clock() - self.t0) * 1000.0

    def poll(self, device: AmdDeviceReadings) -> str | None:
        """Read the counter once. Returns the failure reason, or ``None``."""
        try:
            count = self.backend.energy_count(device.index)
        except NvmlCallError as exc:
            device.poll_errors[exc.reason] = device.poll_errors.get(exc.reason, 0) + 1
            return exc.reason
        poll = EnergyPoll(
            self.offset_ms(), count.accumulator, count.resolution_uj, count.timestamp_ns
        )
        if len(device.polls) >= self.max_samples:
            # The end read must survive the cap, so the newest poll replaces
            # the last one kept and the evidence refuses a gapped series.
            device.capped = True
            device.polls[-1] = poll
        else:
            device.polls.append(poll)
        return None

    def poll_all(self) -> None:
        for device in self.readings:
            self.poll(device)

    def check_processes(self) -> None:
        self.processes.checks += 1
        offset = self.offset_ms()
        for device in self.readings:
            try:
                pids = self.backend.running_pids(device.index)
            except NvmlCallError as exc:
                errors = self.processes.listing_errors
                errors[exc.reason] = errors.get(exc.reason, 0) + 1
                continue
            for pid in pids:
                observe_process(
                    self.processes,
                    self.process_table,
                    self.roots,
                    pid=pid,
                    device=device.index,
                    seen_by=SEEN_BY_PROCESS_LIST,
                    offset_ms=offset,
                )


def record_amdsmi_window(
    backend: AmdsmiBackend,
    devices: Sequence[int],
    argv: Sequence[str],
    *,
    interval_ms: float = DEFAULT_INTERVAL_MS,
    max_samples: int = DEFAULT_MAX_SAMPLES,
    gpu_pids: Sequence[int] = (),
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    launcher: Callable[[Sequence[str]], ChildProcess] = default_launcher,
    process_table: ProcessTable | None = None,
) -> AmdWindowRecord:
    """Bracket ``argv`` with energy counter reads and poll the counter during it.

    ``OSError`` from the launcher and ``KeyboardInterrupt`` propagate; on
    an interrupt the child is stopped first.
    """
    recorder = _AmdRecorder(
        backend,
        devices,
        max_samples=max_samples,
        clock=clock,
        process_table=process_table or default_process_table(),
        gpu_pids=gpu_pids,
    )
    for device in recorder.readings:
        device.start_error = recorder.poll(device)
    recorder.check_processes()

    child = launcher(argv)
    recorder.roots = recorder.roots | {child.pid}
    interval_s = interval_ms / 1000.0
    try:
        next_tick = clock() + interval_s
        while child.poll() is None:
            delay = next_tick - clock()
            if delay > 0:
                sleep(delay)
            next_tick += interval_s
            if next_tick < clock():
                next_tick = clock() + interval_s
            recorder.poll_all()
            recorder.check_processes()
    except KeyboardInterrupt:
        _stop(child)
        raise
    exit_code = child.wait()

    recorder.check_processes()
    for device in recorder.readings:
        device.end_error = recorder.poll(device)
    return AmdWindowRecord(
        devices=recorder.readings,
        processes=recorder.processes,
        interval_ms=interval_ms,
        max_samples=max_samples,
        window_ms=recorder.offset_ms(),
        child_pid=child.pid,
        exit_code=exit_code,
        allowed_roots=recorder.roots,
    )
