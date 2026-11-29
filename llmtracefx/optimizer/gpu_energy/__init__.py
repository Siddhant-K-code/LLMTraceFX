"""GPU energy and power evidence through NVML, dcgm-exporter or AMD SMI.

``pynvml`` (the optional ``nvidia-ml-py`` extra) is only imported by
:func:`.nvml.load_backend`, and ``amdsmi`` only by
:func:`.amd_smi.load_amdsmi_backend`, so importing this package never
needs either.
"""

from .amd_capability import AmdsmiCapability, check_amdsmi_capability
from .amd_evidence import build_amdsmi_evidence
from .amd_smi import AmdsmiBackend, EnergyCount, load_amdsmi_backend
from .amd_window import AmdWindowRecord, record_amdsmi_window
from .capability import NvmlCapability, check_capability, probe_capability
from .evidence import EVIDENCE_KIND, build_evidence, write_evidence
from .nvml import NvmlBackend, NvmlCallError, NvmlUnavailable, load_backend
from .window import WindowRecord, record_window

__all__ = [
    "EVIDENCE_KIND",
    "AmdWindowRecord",
    "AmdsmiBackend",
    "AmdsmiCapability",
    "EnergyCount",
    "NvmlBackend",
    "NvmlCallError",
    "NvmlCapability",
    "NvmlUnavailable",
    "WindowRecord",
    "build_amdsmi_evidence",
    "build_evidence",
    "check_amdsmi_capability",
    "check_capability",
    "load_amdsmi_backend",
    "load_backend",
    "probe_capability",
    "record_amdsmi_window",
    "record_window",
    "write_evidence",
]
