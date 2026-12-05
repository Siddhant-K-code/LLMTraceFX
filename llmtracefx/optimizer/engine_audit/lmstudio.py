"""LM Studio probes for ``audit-engine``.

Prompts go to the OpenAI-compatible ``/v1/chat/completions``, which loads
the model on first use and reports ``usage.prompt_tokens`` but not cached
tokens (lmstudio-ai/lmstudio-bug-tracker#2390), so ``prefix_cache`` rests
on client-measured TTFT alone.

The loaded context comes from ``GET /api/v1/models`` (LM Studio 0.4 and
later), else ``GET /api/v0/models``, else the ``model_info`` of one
``POST /api/v0/chat/completions``. That last request also names the
runtime and its version. ``--num-ctx`` is the context the model was
loaded with; ``config_echo`` checks that LM Studio kept it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..collectors.openai_api import StreamingTransport
from .openai_compat import ChatClient, CompatAuditConfig
from .probes import Prompt, Sample, random_nonce
from .report import EngineAuditReport
from .runner import (
    EngineAdapter,
    EngineFacts,
    VersionInfo,
    fetch_json,
    positive_int,
    run_audit,
)

ENGINE = "lmstudio"
DEFAULT_BASE_URL = "http://localhost:1234"
MODELS_V1_PATH = "/api/v1/models"
MODELS_V0_PATH = "/api/v0/models"
CHAT_V0_PATH = "/api/v0/chat/completions"
_MAX_LABEL_CHARS = 128

TRUNCATION_REMEDY = (
    "load the model with a context that holds your prompts "
    "(lms load MODEL --context-length N) and confirm it with lms ps"
)


def echo_remedy(model: str, requested: int) -> str:
    return (
        f"load it with lms load {model} --context-length {requested} and "
        "confirm with lms ps; MLX models have been reported to ignore the "
        "requested context (lmstudio-ai/lmstudio-bug-tracker#2318, #2323)"
    )


@dataclass(frozen=True)
class LmStudioAuditConfig(CompatAuditConfig):
    base_url: str = DEFAULT_BASE_URL


def _label(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value[:_MAX_LABEL_CHARS]


@dataclass(frozen=True)
class _Context:
    effective: int | None = None
    effective_source: str | None = None
    trained: int | None = None
    trained_source: str | None = None
    note: str | None = None
    ambiguous: bool = False


def _v1_instance(
    model: str, chosen: list[dict[str, Any]], trained: int | None
) -> _Context:
    source = f"GET {MODELS_V1_PATH}"

    def unknown(note: str, ambiguous: bool = False) -> _Context:
        return _Context(None, None, trained, source, note, ambiguous)

    if not chosen:
        return unknown(f"{source} lists {model} with no loaded instance")
    if len(chosen) > 1:
        ids = ", ".join(str(_label(item.get("id"))) for item in chosen[:5])
        return unknown(
            f"{model} has {len(chosen)} loaded instances ({ids}); pass one "
            "instance id as --model",
            ambiguous=True,
        )
    config = chosen[0].get("config")
    effective = positive_int(
        config.get("context_length") if isinstance(config, dict) else None
    )
    if effective is None:
        return unknown(f"{source} has no context_length for {model}")
    return _Context(effective, source, trained, source)


def context_from_v1(payload: Any, model: str) -> _Context | None:
    """The model's loaded instance in ``GET /api/v1/models``.

    ``None`` when the model is not listed. A key with several loaded
    instances gives no effective context: the request may go to any.
    """
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return None
    for entry in models:
        if not isinstance(entry, dict):
            continue
        listed = entry.get("loaded_instances")
        instances = [
            item
            for item in (listed if isinstance(listed, list) else [])
            if isinstance(item, dict)
        ]
        if entry.get("key") == model:
            chosen = instances
        else:
            chosen = [item for item in instances if item.get("id") == model]
            if not chosen:
                continue
        trained = positive_int(entry.get("max_context_length"))
        return _v1_instance(model, chosen, trained)
    return None


def context_from_v0(payload: Any, model: str) -> _Context | None:
    """The model's entry in ``GET /api/v0/models``."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return None
    source = f"GET {MODELS_V0_PATH}"
    for entry in data:
        if isinstance(entry, dict) and entry.get("id") == model:
            effective = positive_int(entry.get("loaded_context_length"))
            trained = positive_int(entry.get("max_context_length"))
            return _Context(
                effective,
                source,
                trained,
                source,
                (
                    None
                    if effective is not None
                    else f"{source} has no loaded "
                    f"context for {model} (state {entry.get('state')!r})"
                ),
            )
    return None


class LmStudioEngine(EngineAdapter):
    name = ENGINE
    count_field = "usage.prompt_tokens"
    finish_field = "finish_reason"
    truncation_remedy = TRUNCATION_REMEDY

    def __init__(
        self,
        config: LmStudioAuditConfig,
        *,
        transport: StreamingTransport,
        clock: Callable[[], float],
    ) -> None:
        self.config = config
        self.endpoint = config.base_url
        self.transport = transport
        self.client = ChatClient(config, transport=transport, clock=clock)

    def fetch(self, method: str, path: str, body: Any = None) -> tuple[Any, str | None]:
        return fetch_json(
            self.config.base_url,
            method,
            path,
            body,
            transport=self.transport,
            timeout_seconds=self.config.request_timeout_seconds,
        )

    def send(self, prompt: Prompt, predicted: float | None, *, timed: bool) -> Sample:
        return self.client.send(prompt, predicted, timed=timed).sample

    def warmup_hint(self, sample: Sample) -> str:
        if sample.http_status is None:
            return (
                f"; is the LM Studio server running at {self.config.base_url} "
                "(lms server start)?"
            )
        return ""

    def runtime(self) -> tuple[VersionInfo, int | None]:
        """The runtime and the model's context from one v0 request."""
        source = f"POST {CHAT_V0_PATH}"
        payload, error = self.fetch(
            "POST",
            CHAT_V0_PATH,
            {
                "model": self.config.model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 1,
                "temperature": 0,
                "stream": False,
            },
        )
        if error is not None or not isinstance(payload, dict):
            return VersionInfo(None, source, error or "not a JSON object"), None
        info = payload.get("model_info")
        context = positive_int(
            info.get("context_length") if isinstance(info, dict) else None
        )
        runtime = payload.get("runtime")
        name = _label(runtime.get("name")) if isinstance(runtime, dict) else None
        version = _label(runtime.get("version")) if isinstance(runtime, dict) else None
        if version is None:
            return VersionInfo(None, source, "the response named no runtime"), context
        label = f"{name} {version}" if name else version
        return VersionInfo(label, f"runtime of {source}"), context

    def facts(self, warmup: Sample) -> EngineFacts:
        version, v0_context = self.runtime()
        notes: list[str] = []
        found: _Context | None = None
        for path, parse in (
            (MODELS_V1_PATH, context_from_v1),
            (MODELS_V0_PATH, context_from_v0),
        ):
            payload, error = self.fetch("GET", path)
            if error is not None:
                notes.append(error)
                continue
            found = parse(payload, self.config.model)
            if found is None:
                notes.append(f"GET {path} did not list {self.config.model}")
                continue
            if found.note is not None:
                notes.append(found.note)
            if found.effective is not None or found.note is not None:
                break
        found = found or _Context()
        effective, source = found.effective, found.effective_source
        # With several loaded instances, the v0 request may have reached a
        # different one than the probes will.
        if effective is None and v0_context is not None and not found.ambiguous:
            effective, source = v0_context, f"model_info of POST {CHAT_V0_PATH}"
        return EngineFacts(
            version=version,
            effective_context=effective,
            effective_context_source=source,
            trained_context=found.trained,
            trained_context_source=found.trained_source,
            notes=tuple(notes) if effective is None else (),
        )

    def echo_remedy(
        self, requested: int, effective: int, trained: int | None
    ) -> str | None:
        if trained is not None and requested > trained:
            return f"load it with a context of {trained} or less, its trained maximum"
        return echo_remedy(self.config.model, requested)

    def settings(self) -> dict[str, Any]:
        return self.config.to_dict()


def run_lmstudio_audit(
    config: LmStudioAuditConfig,
    *,
    transport: StreamingTransport,
    clock: Callable[[], float] = time.perf_counter,
    nonce: Callable[[], str] = random_nonce,
) -> EngineAuditReport:
    """Run the selected probes against one model on LM Studio."""
    engine = LmStudioEngine(config, transport=transport, clock=clock)
    return run_audit(config, engine, nonce=nonce)
