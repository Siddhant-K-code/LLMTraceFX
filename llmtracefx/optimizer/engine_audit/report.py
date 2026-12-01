"""The ``audit-engine`` report: JSON for tools, text for people."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .probes import (
    CLAIMS,
    NOT_OBSERVED,
    OUTCOMES,
    Calibration,
    ProbeResult,
    Sample,
    exit_code,
)

REPORT_KIND = "llmtracefx.engine_audit"
REPORT_SCHEMA_VERSION = 1
REPORT_FILE_NAME = "engine_audit.json"


@dataclass(frozen=True)
class EngineInfo:
    name: str
    endpoint: str
    version: str | None
    version_source: str
    version_error: str | None = None

    def label(self) -> str:
        return f"{self.name} {self.version or '(version unknown)'}"


@dataclass(frozen=True)
class ModelInfo:
    """What the engine says about the loaded model, and where it said it."""

    name: str
    digest: str | None = None
    requested_context: int | None = None
    effective_context: int | None = None
    effective_context_source: str | None = None
    trained_context: int | None = None
    trained_context_source: str | None = None
    load_ms: float | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class EngineAuditReport:
    engine: EngineInfo
    model: ModelInfo
    settings: Mapping[str, Any]
    probes: tuple[ProbeResult, ...]
    created_at: str
    calibration: Calibration | None = None
    calibration_requests: tuple[Sample, ...] = ()
    warmup: Sample | None = None
    thresholds: Mapping[str, float] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        return exit_code(self.probes)

    def counts(self) -> dict[str, int]:
        return {
            outcome: sum(1 for probe in self.probes if probe.outcome == outcome)
            for outcome in OUTCOMES
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": REPORT_KIND,
            "schema_version": REPORT_SCHEMA_VERSION,
            "created_at": self.created_at,
            "engine": {
                "name": self.engine.name,
                "endpoint": self.engine.endpoint,
                "version": self.engine.version,
                "version_source": self.engine.version_source,
                "version_error": self.engine.version_error,
            },
            "model": {
                "name": self.model.name,
                "digest": self.model.digest,
                "requested_context": self.model.requested_context,
                "effective_context": self.model.effective_context,
                "effective_context_source": self.model.effective_context_source,
                "trained_context": self.model.trained_context,
                "trained_context_source": self.model.trained_context_source,
                "load_ms": self.model.load_ms,
                "notes": list(self.model.notes),
            },
            "settings": dict(self.settings),
            "thresholds": dict(self.thresholds),
            "warmup": None if self.warmup is None else self.warmup.to_dict(),
            "calibration": (
                None if self.calibration is None else self.calibration.to_dict()
            ),
            "calibration_requests": [s.to_dict() for s in self.calibration_requests],
            "probes": [probe.to_dict() for probe in self.probes],
            "claims": {probe.probe: CLAIMS[probe.probe] for probe in self.probes},
            "counts": self.counts(),
            "exit_code": self.exit_code,
        }


def _context(value: int | None, source: str | None) -> str:
    if value is None:
        return "unknown"
    return f"{value}" if source is None else f"{value} ({source})"


def render_text(report: EngineAuditReport) -> str:
    model = report.model
    digest = "" if model.digest is None else f" (digest {model.digest[:12]})"
    lines = [
        f"Engine audit: {report.engine.label()} at {report.engine.endpoint}",
        f"Model: {model.name}{digest}",
        "Context: requested "
        + ("none" if model.requested_context is None else str(model.requested_context))
        + ", loaded "
        + _context(model.effective_context, model.effective_context_source)
        + ", trained "
        + _context(model.trained_context, model.trained_context_source),
    ]
    if report.calibration is not None:
        calibration = report.calibration
        lines.append(
            f"Calibration: prompt tokens = {calibration.intercept:.1f} + "
            f"{calibration.tokens_per_unit:.3f} per record "
            f"({len(calibration.points)} requests, worst residual "
            f"{calibration.max_relative_residual:.1%})"
        )
    lines.extend(f"Note: {note}" for note in model.notes)
    lines.append("")
    width = max((len(probe.probe) for probe in report.probes), default=0)
    for probe in report.probes:
        outcome = "NOT OBSERVED" if probe.outcome == NOT_OBSERVED else probe.outcome
        lines.append(f"{probe.probe:<{width}}  {outcome:<12}  {probe.detail}")
        if probe.remedy is not None:
            lines.append(f"{'':<{width}}  {'':<12}  Remedy: {probe.remedy}")
    lines.append("")
    missing = report.counts()[NOT_OBSERVED]
    if missing:
        noun = "claim" if missing == 1 else "claims"
        lines.append(f"{missing} {noun} not observed (exit 2).")
    else:
        lines.append("No claim was contradicted (exit 0).")
    return "\n".join(lines)
