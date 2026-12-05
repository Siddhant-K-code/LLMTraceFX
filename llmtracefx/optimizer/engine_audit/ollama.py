"""Ollama probes for ``audit-engine``.

Requests go to the native ``/api/chat`` API through the ``collect-ollama``
client, so each final chunk carries ``prompt_eval_count``,
``prompt_eval_cached_count`` (Ollama 0.33.3 and later) and
``prompt_eval_duration``. The context the model runs with comes from
``GET /api/ps``; the trained maximum from ``POST /api/show``.

Every request sends the same options, because a different ``num_ctx`` makes
Ollama reload the model and that load would land in a measurement. A
warm-up request loads the model before anything is timed.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..collectors.ollama import (
    DEFAULT_BASE_URL,
    OllamaError,
    OllamaSettings,
    parse_server_metrics,
    probe_version,
    stream_request,
)
from ..collectors.openai_api import StreamingTransport
from .probes import (
    EngineAuditError,
    Prompt,
    Sample,
    needle_found,
    random_nonce,
)
from .report import EngineAuditReport
from .runner import (
    AuditConfig,
    EngineAdapter,
    EngineFacts,
    VersionInfo,
    fetch_json,
    positive_int,
    run_audit,
)

ENGINE = "ollama"
PS_PATH = "/api/ps"
SHOW_PATH = "/api/show"

TRUNCATION_REMEDY = (
    "send truncate: false in the request body so Ollama refuses an over-long "
    "prompt with HTTP 400, or raise num_ctx (OLLAMA_CONTEXT_LENGTH sets the "
    "server default)"
)


def capped_remedy(trained: int) -> str:
    return (
        f"request num_ctx {trained} or less: Ollama caps it at the model's "
        "trained context length"
    )


@dataclass(frozen=True)
class OllamaAuditConfig(AuditConfig):
    base_url: str = DEFAULT_BASE_URL

    def check_engine_settings(self) -> None:
        self.settings()

    def settings(self) -> OllamaSettings:
        try:
            return OllamaSettings(
                base_url=self.base_url,
                model=self.model,
                num_predict=self.max_output_tokens,
                temperature=0.0,
                seed=0,
                num_ctx=self.num_ctx,
                request_timeout_seconds=self.request_timeout_seconds,
            )
        except OllamaError as exc:
            raise EngineAuditError(str(exc)) from None

    def to_dict(self) -> dict[str, Any]:
        settings = self.settings()
        return {
            "api": f"POST {settings.api_url}",
            "options": settings.options(),
            **self.audit_settings(),
        }


def _fetch(
    settings: OllamaSettings,
    method: str,
    path: str,
    body: Mapping[str, Any] | None,
    transport: StreamingTransport,
) -> tuple[Any, str | None]:
    return fetch_json(
        settings.base_url,
        method,
        path,
        body,
        transport=transport,
        timeout_seconds=settings.request_timeout_seconds,
    )


def _names(model: str) -> set[str]:
    names = {model}
    if ":" not in model.rsplit("/", 1)[-1]:
        names.add(f"{model}:latest")
    return names


@dataclass(frozen=True)
class _Loaded:
    context_length: int | None
    digest: str | None
    note: str | None


def loaded_model(settings: OllamaSettings, transport: StreamingTransport) -> _Loaded:
    """The model's entry in ``GET /api/ps``: its context and digest."""
    payload, error = _fetch(settings, "GET", PS_PATH, None, transport)
    if error is not None:
        return _Loaded(None, None, error)
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return _Loaded(None, None, f"GET {PS_PATH}: no models list")
    names = _names(settings.model)
    for entry in models:
        if not isinstance(entry, dict):
            continue
        if entry.get("name") in names or entry.get("model") in names:
            digest = entry.get("digest")
            context = positive_int(entry.get("context_length"))
            note = (
                None
                if context is not None
                else f"GET {PS_PATH} has no context_length for the model; "
                "Ollama added it in a later release"
            )
            return _Loaded(
                context,
                digest[:128] if isinstance(digest, str) and digest else None,
                note,
            )
    return _Loaded(
        None, None, f"GET {PS_PATH} did not list {settings.model} after the warm-up"
    )


def trained_context(
    settings: OllamaSettings, transport: StreamingTransport
) -> tuple[int | None, str | None]:
    """``<architecture>.context_length`` from ``POST /api/show``."""
    payload, error = _fetch(
        settings, "POST", SHOW_PATH, {"model": settings.model}, transport
    )
    if error is not None:
        return None, error
    info = payload.get("model_info") if isinstance(payload, dict) else None
    if not isinstance(info, dict):
        return None, f"POST {SHOW_PATH}: no model_info"
    architecture = info.get("general.architecture")
    if not isinstance(architecture, str) or not architecture:
        return None, f"POST {SHOW_PATH}: no general.architecture"
    value = positive_int(info.get(f"{architecture}.context_length"))
    if value is None:
        return None, f"POST {SHOW_PATH}: no {architecture}.context_length"
    return value, None


class OllamaEngine(EngineAdapter):
    """Requests through the ``collect-ollama`` client to ``/api/chat``."""

    name = ENGINE
    count_field = "prompt_eval_count"
    finish_field = "done_reason"
    truncation_remedy = TRUNCATION_REMEDY

    def __init__(
        self,
        config: OllamaAuditConfig,
        *,
        transport: StreamingTransport,
        clock: Callable[[], float],
    ) -> None:
        self.config = config
        self.ollama = config.settings()
        self.endpoint = self.ollama.base_url
        self.transport = transport
        self.clock = clock
        self.version = VersionInfo(None, f"GET {self.ollama.version_url}")

    def preflight(self) -> None:
        version = probe_version(self.ollama, transport=self.transport, credential=None)
        self.version = VersionInfo(
            version.version, f"GET {self.ollama.version_url}", version.error
        )

    def send(self, prompt: Prompt, predicted: float | None, *, timed: bool) -> Sample:
        stream, _ = stream_request(
            self.ollama,
            prompt=prompt.text,
            system_prompt=None,
            transport=self.transport,
            credential=None,
            clock=self.clock,
            keep_text=True,
        )
        metrics = None if stream.final is None else parse_server_metrics(stream.final)
        return Sample(
            prompt_sha256=prompt.sha256,
            units=prompt.units,
            predicted_tokens=predicted,
            http_status=stream.status,
            failure=stream.failure,
            error=stream.failure_message,
            ttft_ms=stream.ms(stream.first_output_at),
            prompt_tokens=(
                None if metrics is None else metrics.count("prompt_eval_count")
            ),
            cached_tokens=(
                None if metrics is None else metrics.count("prompt_eval_cached_count")
            ),
            prompt_eval_ms=(
                None if metrics is None else metrics.ms("prompt_eval_duration")
            ),
            load_ms=None if metrics is None else metrics.ms("load_duration"),
            done_reason=stream.done_reason(),
            needle_found=(
                None
                if stream.final is None
                else needle_found(prompt.code, stream.response_text())
            ),
        )

    def warmup_hint(self, sample: Sample) -> str:
        if sample.http_status is None:
            return f"; is Ollama running at {self.ollama.base_url}?"
        if sample.http_status == 404:
            model = self.ollama.model
            return f"; is {model} pulled (ollama pull {model})?"
        return ""

    def facts(self, warmup: Sample) -> EngineFacts:
        loaded = loaded_model(self.ollama, self.transport)
        trained, trained_note = trained_context(self.ollama, self.transport)
        return EngineFacts(
            version=self.version,
            digest=loaded.digest,
            effective_context=loaded.context_length,
            effective_context_source=f"GET {PS_PATH}",
            trained_context=trained,
            trained_context_source=f"POST {SHOW_PATH}",
            notes=tuple(
                note for note in (loaded.note, trained_note) if note is not None
            ),
        )

    def echo_remedy(
        self, requested: int, effective: int, trained: int | None
    ) -> str | None:
        return capped_remedy(trained) if trained == effective else None

    def settings(self) -> dict[str, Any]:
        return self.config.to_dict()


def run_ollama_audit(
    config: OllamaAuditConfig,
    *,
    transport: StreamingTransport,
    clock: Callable[[], float] = time.perf_counter,
    nonce: Callable[[], str] = random_nonce,
) -> EngineAuditReport:
    """Run the selected probes against one Ollama model.

    Raises :class:`EngineAuditError` only when the warm-up request fails,
    since nothing after it can be measured.
    """
    engine = OllamaEngine(config, transport=transport, clock=clock)
    return run_audit(config, engine, nonce=nonce)
