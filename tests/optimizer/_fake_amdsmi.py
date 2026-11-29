"""A scripted amdsmi backend and a fake ``amdsmi`` module for gpu-energy tests.

Each fake device draws a constant power, so its energy accumulator is a
linear function of the fake clock. Accumulator values can be replaced by a
script, and any read by an error reason, which is how the wrap and
refusal paths are reached. :func:`fake_amdsmi_module` mirrors the names,
return shapes and exceptions of the real package at ROCm/amdsmi commit
1e91f3c1527617066f50c22f9ec4368fe82e1a3c.
"""

from __future__ import annotations

import enum
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from _fake_nvml import FakeClock

from llmtracefx.optimizer.gpu_energy.amd_smi import EnergyCount
from llmtracefx.optimizer.gpu_energy.nvml import NvmlCallError, NvmlUnavailable

#: What ROCm SMI reports for every ASIC (rocm_smi.cc kEnergyCounterResolution).
RESOLUTION_UJ = 15.3


@dataclass
class FakeAmdDevice:
    name: str = "AMD Instinct MI300X"
    uuid: str = "1fff74a1-0000-1000-80ea-c24a3f6e1a2b"
    power_w: float = 300.0
    accumulator_base: int = 1_000_000
    resolution_uj: float = RESOLUTION_UJ
    power_cap_w: float | None = 750.0
    partition: str | None = "SPX"
    #: Accumulator values for successive energy reads, instead of the clock
    #: driven counter. The capability probe reads once before the window.
    #: The last value repeats once the script runs out.
    energy_script: list[int] | None = None
    #: Fail only these energy reads (0 based call numbers) with this reason.
    energy_error_calls: frozenset[int] = frozenset()
    energy_error: str = "call_failed"
    #: Fail every energy read with this reason.
    energy_unsupported: str | None = None
    pids: Callable[[float], tuple[int, ...]] = lambda _t: ()
    pids_error: str | None = None
    energy_calls: int = field(default=0, init=False)


class FakeAmdsmi:
    def __init__(
        self,
        devices: Sequence[FakeAmdDevice],
        clock: FakeClock,
        *,
        init_error: NvmlUnavailable | None = None,
    ) -> None:
        self.devices = list(devices)
        self.clock = clock
        self.t0 = clock.now
        self.init_error = init_error
        self.shutdowns = 0

    def init(self) -> None:
        if self.init_error is not None:
            raise self.init_error

    def shutdown(self) -> None:
        self.shutdowns += 1

    def versions(self) -> dict[str, str | None]:
        return {
            "amdsmi_lib_version": "26.2.0",
            "rocm_version": "7.2.4",
            "driver_version": "6.16.6",
            "amdsmi_package_version": "27.2.0",
        }

    def device_count(self) -> int:
        return len(self.devices)

    def device_name(self, index: int) -> str:
        return self.devices[index].name

    def device_uuid(self, index: int) -> str:
        return self.devices[index].uuid

    def energy_count(self, index: int) -> EnergyCount:
        device = self.devices[index]
        call = device.energy_calls
        device.energy_calls += 1
        if device.energy_unsupported is not None:
            raise NvmlCallError(device.energy_unsupported, "energy read failed")
        if call in device.energy_error_calls:
            raise NvmlCallError(device.energy_error, "energy read failed")
        if device.energy_script is not None:
            value = device.energy_script[min(call, len(device.energy_script) - 1)]
        else:
            joules = device.power_w * (self.clock.now - self.t0)
            value = device.accumulator_base + int(joules * 1e6 / device.resolution_uj)
        return EnergyCount(value, device.resolution_uj, int(self.clock.now * 1e9))

    def power_cap_w(self, index: int) -> float:
        cap = self.devices[index].power_cap_w
        if cap is None:
            raise NvmlCallError("not_supported", "no power cap")
        return cap

    def compute_partition(self, index: int) -> str:
        partition = self.devices[index].partition
        if partition is None:
            raise NvmlCallError("not_supported", "no partition")
        return partition

    def running_pids(self, index: int) -> tuple[int, ...]:
        device = self.devices[index]
        if device.pids_error is not None:
            raise NvmlCallError(device.pids_error, "listing failed")
        return device.pids(self.clock.now)


class AmdSmiStatus(enum.IntEnum):
    """A subset of the real enum, with the real values."""

    SUCCESS = 0
    INVAL = 1
    NOT_SUPPORTED = 2
    FAIL_LOAD_MODULE = 4
    NO_PERM = 10
    OUT_OF_RESOURCES = 15
    INIT_ERROR = 18
    DRIVER_NOT_LOADED = 34


class AmdSmiInitFlags(enum.IntEnum):
    INIT_AMD_GPUS = 2


class AmdSmiException(Exception):
    pass


class AmdSmiLibraryException(AmdSmiException):
    def __init__(self, err_code: int) -> None:
        super().__init__(err_code)
        self.err_code = abs(err_code)


class FakeHandle:
    def __init__(self, index: int) -> None:
        self.index = index


def fake_amdsmi_module(
    *,
    init_error: int | None = None,
    errors: dict[str, int] | None = None,
    energy: dict[str, Any] | None = None,
    processes: list[dict[str, Any]] | None = None,
) -> types.SimpleNamespace:
    """A namespace with the ``amdsmi`` names the backend calls.

    ``errors`` maps a function name to the status code it raises with.
    """
    errors = errors or {}
    calls: list[str] = []

    def call(name: str, result: Any) -> Callable[..., Any]:
        def function(*_args: Any) -> Any:
            calls.append(name)
            if name in errors:
                raise AmdSmiLibraryException(errors[name])
            return result

        return function

    def init(_flag: int) -> None:
        calls.append("amdsmi_init")
        if init_error is not None:
            raise AmdSmiLibraryException(init_error)

    return types.SimpleNamespace(
        __version__="27.2.0",
        calls=calls,
        AmdSmiStatus=AmdSmiStatus,
        AmdSmiInitFlags=AmdSmiInitFlags,
        AmdSmiException=AmdSmiException,
        AmdSmiLibraryException=AmdSmiLibraryException,
        amdsmi_init=init,
        amdsmi_shut_down=call("amdsmi_shut_down", None),
        amdsmi_get_processor_handles=call(
            "amdsmi_get_processor_handles", [FakeHandle(0), FakeHandle(1)]
        ),
        amdsmi_get_lib_version=call(
            "amdsmi_get_lib_version",
            {"major": 26, "minor": 2, "release": 0, "build": "0"},
        ),
        amdsmi_get_rocm_version=call("amdsmi_get_rocm_version", (True, "7.2.4")),
        amdsmi_get_gpu_driver_info=call(
            "amdsmi_get_gpu_driver_info",
            {"driver_name": "amdgpu", "driver_version": "6.16.6", "driver_date": ""},
        ),
        amdsmi_get_gpu_asic_info=call(
            "amdsmi_get_gpu_asic_info", {"market_name": "AMD Instinct MI300X"}
        ),
        amdsmi_get_gpu_device_uuid=call("amdsmi_get_gpu_device_uuid", "uuid-0"),
        amdsmi_get_energy_count=call(
            "amdsmi_get_energy_count",
            energy
            or {
                "energy_accumulator": 123_456,
                "counter_resolution": RESOLUTION_UJ,
                "timestamp": 9_000_000_000,
            },
        ),
        amdsmi_get_power_cap_info=call(
            "amdsmi_get_power_cap_info", {"power_cap": 750_000_000}
        ),
        amdsmi_get_gpu_compute_partition=call(
            "amdsmi_get_gpu_compute_partition", "CPX"
        ),
        amdsmi_get_gpu_process_list=call(
            "amdsmi_get_gpu_process_list",
            (
                processes
                if processes is not None
                else [{"name": "python", "pid": 7}, {"name": "python", "pid": 3}]
            ),
        ),
    )
