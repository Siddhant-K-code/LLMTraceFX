"""Report what amdsmi can measure on this machine, without running anything."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .amd_smi import AMDSMI_ERROR, AmdsmiBackend
from .capability import (
    CAPABILITY_KIND,
    NO_DEVICES,
    NO_POWER_READINGS,
    SUPPORTED,
    Probe,
    _optional,
    _probe,
    uuid_sha256,
)
from .nvml import NO_PERMISSION, NOT_SUPPORTED, NvmlCallError, NvmlUnavailable

#: The compute partition mode in which one device is one GPU.
SINGLE_PARTITION = "SPX"


@dataclass(frozen=True)
class AmdDeviceCapability:
    index: int
    name: str | None
    uuid_sha256: str | None
    compute_partition: str | None
    power_cap_w: float | None
    energy_counter: Probe
    process_listing: Probe

    @property
    def can_measure(self) -> bool:
        return self.energy_counter.supported

    @property
    def shares_device(self) -> bool:
        """Other partitions may share this device's readings."""
        return (
            self.compute_partition is not None
            and self.compute_partition.upper() != SINGLE_PARTITION
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "uuid_sha256": self.uuid_sha256,
            "compute_partition": self.compute_partition,
            "power_cap_w": self.power_cap_w,
            "energy_counter": self.energy_counter.as_dict(),
            "process_listing": self.process_listing.as_dict(),
        }


@dataclass(frozen=True)
class AmdsmiCapability:
    state: str
    message: str
    versions: dict[str, str | None] = field(default_factory=dict)
    devices: tuple[AmdDeviceCapability, ...] = ()

    @property
    def is_supported(self) -> bool:
        return self.state == SUPPORTED

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": CAPABILITY_KIND,
            "schema_version": "1",
            "source": "amdsmi",
            "state": self.state,
            "supported": self.is_supported,
            "message": self.message,
            "collector": dict(self.versions),
            "devices": [device.as_dict() for device in self.devices],
        }


def probe_amd_device(backend: AmdsmiBackend, index: int) -> AmdDeviceCapability:
    uuid = _optional(lambda: backend.device_uuid(index))
    return AmdDeviceCapability(
        index=index,
        name=_optional(lambda: backend.device_name(index)),
        uuid_sha256=None if uuid is None else uuid_sha256(uuid),
        compute_partition=_optional(lambda: backend.compute_partition(index)),
        power_cap_w=_optional(lambda: backend.power_cap_w(index)),
        energy_counter=_probe(lambda: backend.energy_count(index)),
        process_listing=_probe(lambda: backend.running_pids(index)),
    )


def probe_amdsmi_capability(backend: AmdsmiBackend) -> AmdsmiCapability:
    """Probe an initialised backend. Every device query is actually tried."""
    versions = backend.versions()
    try:
        count = backend.device_count()
    except NvmlCallError as exc:
        return AmdsmiCapability(
            state=AMDSMI_ERROR,
            message=f"amdsmi could not list GPUs: {exc}",
            versions=versions,
        )
    if count == 0:
        return AmdsmiCapability(
            state=NO_DEVICES, message="amdsmi reports no AMD GPUs", versions=versions
        )
    devices = tuple(probe_amd_device(backend, index) for index in range(count))
    if not any(device.can_measure for device in devices):
        reasons = sorted({str(device.energy_counter.reason) for device in devices})
        hint = ""
        if NO_PERMISSION in reasons:
            hint = " Some queries need more privileges."
        elif reasons == [NOT_SUPPORTED]:
            hint = " The energy counter is only available on Linux bare metal."
        return AmdsmiCapability(
            state=NO_POWER_READINGS,
            message=(
                f"no GPU supports the energy counter ({', '.join(reasons)}).{hint}"
            ),
            versions=versions,
            devices=devices,
        )
    return AmdsmiCapability(
        state=SUPPORTED,
        message=f"amdsmi can read the energy counter on {count} GPU(s)",
        versions=versions,
        devices=devices,
    )


def check_amdsmi_capability(backend_factory: Any) -> AmdsmiCapability:
    """Load, initialise, probe and shut down. Never raises for amdsmi causes."""
    try:
        backend = backend_factory()
        backend.init()
    except NvmlUnavailable as exc:
        return AmdsmiCapability(state=exc.state, message=str(exc))
    try:
        return probe_amdsmi_capability(backend)
    finally:
        backend.shutdown()
