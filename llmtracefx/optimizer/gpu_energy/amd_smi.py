"""The only module that talks to AMD SMI through the ``amdsmi`` package.

``amdsmi`` ships with ROCm (``/opt/rocm/share/amd_smi``) and on PyPI, where
its version must match the installed ROCm. It is imported when a backend
is created, never at module import, so the rest of LLMTraceFX and the
whole test suite run without it. Everything above this module works
against the small :class:`AmdsmiBackend` protocol, which tests replace with
a fake.

API names and units are checked against ROCm/amdsmi at commit
1e91f3c1527617066f50c22f9ec4368fe82e1a3c (tag rocm-7.2.4):

* ``amdsmi_get_energy_count`` returns ``energy_accumulator`` (uint64
  counts), ``counter_resolution`` (float, microjoules per count) and
  ``timestamp`` (uint64 nanoseconds). The amd-smi CLI converts it to joules
  as ``energy_accumulator * counter_resolution / 1e6``.
* ``amdsmi_get_gpu_process_list`` returns at most 1024 processes and
  raises ``OUT_OF_RESOURCES`` when there are more.
* ``amdsmi_get_power_cap_info`` reports ``power_cap`` in microwatts on
  Linux bare metal.

Every amdsmi failure is translated here into the package's typed errors,
so no ``amdsmi`` exception type leaks out and no failure is mistaken for a
value.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from .nvml import (
    CALL_FAILED,
    DRIVER_UNAVAILABLE,
    EXTRA_MISSING,
    LIBRARY_UNAVAILABLE,
    NO_PERMISSION,
    NOT_SUPPORTED,
    NvmlCallError,
    NvmlUnavailable,
)

#: Capability state for an ``amdsmi_init`` failure with no narrower cause.
AMDSMI_ERROR = "amdsmi_error"
#: ``amdsmi_get_gpu_process_list`` had more processes than its buffer.
LIST_TRUNCATED = "list_truncated"

ENERGY_COUNT_CALL = "amdsmi_get_energy_count"
PROCESS_LIST_CALL = "amdsmi_get_gpu_process_list"

_INSTALL_HINT = (
    "Use the amdsmi package that ships with ROCm (pip install "
    "/opt/rocm/share/amd_smi) or the PyPI amdsmi release that matches the "
    "installed ROCm version"
)


@dataclass(frozen=True)
class EnergyCount:
    """One ``amdsmi_get_energy_count`` reading, as the library returned it."""

    accumulator: int
    #: Microjoules per accumulator count, as reported by the library.
    resolution_uj: float
    #: Driver timestamp of the reading in nanoseconds.
    timestamp_ns: int


class AmdsmiBackend(Protocol):
    """The amdsmi calls this package uses, keyed by device index."""

    def init(self) -> None:
        """Initialise amdsmi for AMD GPUs. Raises :class:`NvmlUnavailable`."""
        ...

    def shutdown(self) -> None: ...

    def versions(self) -> dict[str, str | None]:
        """amdsmi library, ROCm, driver and package versions."""
        ...

    def device_count(self) -> int: ...

    def device_name(self, index: int) -> str: ...

    def device_uuid(self, index: int) -> str: ...

    def energy_count(self, index: int) -> EnergyCount: ...

    def power_cap_w(self, index: int) -> float: ...

    def compute_partition(self, index: int) -> str:
        """Compute partition mode, for example ``SPX`` or ``CPX``."""
        ...

    def running_pids(self, index: int) -> tuple[int, ...]:
        """PIDs amdsmi lists as processes on the device."""
        ...


def _status_name(module: Any, code: Any) -> str | None:
    status = getattr(module, "AmdSmiStatus", None)
    if status is None or code is None:
        return None
    try:
        return str(status(code).name)
    except (ValueError, TypeError):
        return None


class AmdsmiModuleBackend:
    """:class:`AmdsmiBackend` backed by the real ``amdsmi`` module."""

    def __init__(self, module: Any) -> None:
        self._smi = module
        self._handles: list[Any] | None = None

    def _call_error(self, exc: Exception, *, truncation: bool = False) -> NvmlCallError:
        name = _status_name(self._smi, getattr(exc, "err_code", None))
        if name == "NOT_SUPPORTED":
            reason = NOT_SUPPORTED
        elif name == "NO_PERM":
            reason = NO_PERMISSION
        elif name == "OUT_OF_RESOURCES" and truncation:
            reason = LIST_TRUNCATED
        else:
            reason = CALL_FAILED
        return NvmlCallError(reason, f"amdsmi error: {exc}")

    def _query(
        self, function: Callable[..., Any], *args: Any, truncation: bool = False
    ) -> Any:
        try:
            return function(*args)
        except self._smi.AmdSmiException as exc:
            raise self._call_error(exc, truncation=truncation) from exc

    def _handle(self, index: int) -> Any:
        if self._handles is None:
            self._handles = list(self._query(self._smi.amdsmi_get_processor_handles))
        if not 0 <= index < len(self._handles):
            raise NvmlCallError(CALL_FAILED, f"amdsmi has no GPU with index {index}")
        return self._handles[index]

    def init(self) -> None:
        smi = self._smi
        try:
            smi.amdsmi_init(smi.AmdSmiInitFlags.INIT_AMD_GPUS)
        except smi.AmdSmiException as exc:
            name = _status_name(smi, getattr(exc, "err_code", None))
            if name in ("DRIVER_NOT_LOADED", "NO_DRV"):
                raise NvmlUnavailable(
                    DRIVER_UNAVAILABLE, "the amdgpu kernel driver is not loaded"
                ) from exc
            if name == "FAIL_LOAD_MODULE":
                raise NvmlUnavailable(
                    LIBRARY_UNAVAILABLE,
                    f"amdsmi could not load a module it needs: {exc}",
                ) from exc
            raise NvmlUnavailable(AMDSMI_ERROR, f"amdsmi_init failed: {exc}") from exc

    def shutdown(self) -> None:
        self._handles = None
        try:
            self._smi.amdsmi_shut_down()
        except self._smi.AmdSmiException:
            # Shutdown is best effort: the handles are already dropped and
            # there is no caller that could act on a failed release.
            pass

    def versions(self) -> dict[str, str | None]:
        smi = self._smi
        library: str | None
        try:
            lib = smi.amdsmi_get_lib_version()
            library = f"{lib['major']}.{lib['minor']}.{lib['release']}"
        except (smi.AmdSmiException, KeyError, TypeError):
            library = None
        rocm: str | None = None
        with contextlib.suppress(Exception):
            ok, text = smi.amdsmi_get_rocm_version()
            rocm = str(text) if ok else None
        driver: str | None = None
        with contextlib.suppress(NvmlCallError, KeyError, TypeError):
            info = self._query(smi.amdsmi_get_gpu_driver_info, self._handle(0))
            driver = str(info["driver_version"])
        package = getattr(smi, "__version__", None)
        if package is None:
            with contextlib.suppress(importlib.metadata.PackageNotFoundError):
                package = importlib.metadata.version("amdsmi")
        return {
            "amdsmi_lib_version": library,
            "rocm_version": rocm,
            "driver_version": driver,
            "amdsmi_package_version": None if package is None else str(package),
        }

    def device_count(self) -> int:
        if self._handles is None:
            self._handles = list(self._query(self._smi.amdsmi_get_processor_handles))
        return len(self._handles)

    def device_name(self, index: int) -> str:
        info = self._query(self._smi.amdsmi_get_gpu_asic_info, self._handle(index))
        return str(info["market_name"])

    def device_uuid(self, index: int) -> str:
        return str(
            self._query(self._smi.amdsmi_get_gpu_device_uuid, self._handle(index))
        )

    def energy_count(self, index: int) -> EnergyCount:
        reading = self._query(self._smi.amdsmi_get_energy_count, self._handle(index))
        return EnergyCount(
            accumulator=int(reading["energy_accumulator"]),
            resolution_uj=float(reading["counter_resolution"]),
            timestamp_ns=int(reading["timestamp"]),
        )

    def power_cap_w(self, index: int) -> float:
        info = self._query(self._smi.amdsmi_get_power_cap_info, self._handle(index))
        # Microwatts on Linux bare metal, the only platform with the counter.
        return int(info["power_cap"]) / 1_000_000.0

    def compute_partition(self, index: int) -> str:
        return str(
            self._query(self._smi.amdsmi_get_gpu_compute_partition, self._handle(index))
        ).strip()

    def running_pids(self, index: int) -> tuple[int, ...]:
        processes = self._query(
            self._smi.amdsmi_get_gpu_process_list,
            self._handle(index),
            truncation=True,
        )
        return tuple(sorted({int(process["pid"]) for process in processes}))


def load_amdsmi_backend() -> AmdsmiBackend:
    """Return the real backend. Raises :class:`NvmlUnavailable` without it."""
    # Without libamd_smi.so the binding prints the loader error to stdout
    # and raises KeyError, so stdout is kept clean for JSON reports. A
    # library older than the package lacks symbols, which ctypes reports
    # as AttributeError.
    try:
        with contextlib.redirect_stdout(sys.stderr):
            module = importlib.import_module("amdsmi")
    except ImportError as exc:
        raise NvmlUnavailable(
            EXTRA_MISSING, f"the amdsmi module is not installed. {_INSTALL_HINT}"
        ) from exc
    except (AttributeError, KeyError, OSError) as exc:
        raise NvmlUnavailable(
            LIBRARY_UNAVAILABLE,
            "the amdsmi module could not load libamd_smi.so, so ROCm is not "
            f"installed here or does not match the package. {_INSTALL_HINT}",
        ) from exc
    return AmdsmiModuleBackend(module)
