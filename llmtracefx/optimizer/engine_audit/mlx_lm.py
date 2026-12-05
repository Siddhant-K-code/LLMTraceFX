"""mlx-lm probes for ``audit-engine``.

``mlx_lm.server`` reports ``usage.prompt_tokens`` and, for a prompt it
found in its prompt cache, ``usage.prompt_tokens_details.cached_tokens``.
It has no context-length setting and evaluates every prompt in full, so
only ``prefix_cache`` applies; the other probes are ``unsupported``.

Given a model it has not loaded, the server downloads and loads it, so the
audit first checks that ``GET /v1/models`` lists the model.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..collectors.openai_api import StreamingTransport
from .openai_compat import ChatClient, CompatAuditConfig
from .probes import EngineAuditError, Prompt, Sample, random_nonce
from .report import EngineAuditReport
from .runner import EngineAdapter, EngineFacts, VersionInfo, fetch_json, run_audit

ENGINE = "mlx-lm"
DEFAULT_BASE_URL = "http://127.0.0.1:8080"
MODELS_PATH = "/v1/models"
SERVER_MODEL = "default_model"
"""The name mlx_lm.server gives the model passed to its --model flag."""
VERSION_SOURCE = "system_fingerprint of the warm-up response"

NO_CONTEXT = (
    "mlx_lm.server has no context-length setting and evaluates every prompt "
    "in full, even past the model's trained length, so there is no limit to "
    "echo, fit or overflow"
)


@dataclass(frozen=True)
class MlxLmAuditConfig(CompatAuditConfig):
    base_url: str = DEFAULT_BASE_URL

    def check_engine_settings(self) -> None:
        super().check_engine_settings()
        if self.num_ctx is not None:
            raise EngineAuditError(
                "--num-ctx does not apply to mlx-lm: mlx_lm.server has no "
                "context-length setting"
            )


def parse_fingerprint(fingerprint: str | None) -> VersionInfo:
    """``<mlx-lm>-<mlx>-<platform>-<gpu>``, as mlx_lm.server builds it."""
    if fingerprint is None:
        return VersionInfo(
            None, VERSION_SOURCE, "the warm-up response had no system_fingerprint"
        )
    parts = fingerprint.split("-")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return VersionInfo(
            None,
            VERSION_SOURCE,
            f"system_fingerprint {fingerprint!r} is not <mlx-lm>-<mlx>-...",
        )
    return VersionInfo(f"{parts[0]} (mlx {parts[1]})", VERSION_SOURCE)


def _listed(payload: Any) -> list[str] | None:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return None
    return [
        entry["id"]
        for entry in data
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    ]


class MlxLmEngine(EngineAdapter):
    name = ENGINE
    count_field = "usage.prompt_tokens"
    finish_field = "finish_reason"
    has_context_limit = False
    no_context_detail = NO_CONTEXT

    def __init__(
        self,
        config: MlxLmAuditConfig,
        *,
        transport: StreamingTransport,
        clock: Callable[[], float],
    ) -> None:
        self.config = config
        self.endpoint = config.base_url
        self.transport = transport
        self.client = ChatClient(config, transport=transport, clock=clock)
        self.fingerprint: str | None = None

    def preflight(self) -> None:
        model = self.config.model
        if model == SERVER_MODEL:
            return
        payload, error = fetch_json(
            self.config.base_url,
            "GET",
            MODELS_PATH,
            None,
            transport=self.transport,
            timeout_seconds=self.config.request_timeout_seconds,
        )
        listed = None if error is not None else _listed(payload)
        if listed is None:
            problem = error or f"GET {MODELS_PATH}: no data list"
            raise EngineAuditError(
                f"could not list the server's models ({problem}); is "
                f"mlx_lm.server running at {self.config.base_url}?"
            )
        if model not in listed:
            shown = ", ".join(listed[:10]) or "none"
            raise EngineAuditError(
                f"GET {MODELS_PATH} does not list {model} (it lists: {shown}). "
                "Given an unlisted model, mlx_lm.server downloads and loads it, "
                f"so pass a listed id, or {SERVER_MODEL} for the model the "
                "server was started with"
            )

    def send(self, prompt: Prompt, predicted: float | None, *, timed: bool) -> Sample:
        exchange = self.client.send(prompt, predicted, timed=timed)
        if self.fingerprint is None:
            self.fingerprint = exchange.fingerprint
        return exchange.sample

    def warmup_hint(self, sample: Sample) -> str:
        if sample.http_status is None:
            return f"; is mlx_lm.server running at {self.config.base_url}?"
        if sample.http_status == 404:
            return "; mlx_lm.server answers 404 when it cannot load or run the model"
        return ""

    def facts(self, warmup: Sample) -> EngineFacts:
        return EngineFacts(version=parse_fingerprint(self.fingerprint))

    def settings(self) -> dict[str, Any]:
        return self.config.to_dict()


def run_mlx_lm_audit(
    config: MlxLmAuditConfig,
    *,
    transport: StreamingTransport,
    clock: Callable[[], float] = time.perf_counter,
    nonce: Callable[[], str] = random_nonce,
) -> EngineAuditReport:
    """Run the selected probes against one model on ``mlx_lm.server``."""
    engine = MlxLmEngine(config, transport=transport, clock=clock)
    return run_audit(config, engine, nonce=nonce)
