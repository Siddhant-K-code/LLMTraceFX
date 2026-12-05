"""An OpenAI-compatible chat client for ``audit-engine``.

``mlx_lm.server`` and LM Studio both serve ``POST /v1/chat/completions``
with ``usage.prompt_tokens`` and ``finish_reason``. A timed request
streams with ``stream_options.include_usage`` so the client measures
TTFT; every other request is sent whole, because LM Studio has been seen
closing a stream without an error when a prompt does not fit (lmstudio-ai/
lmstudio-bug-tracker#1806) while the same prompt sent whole gets HTTP 400.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..collectors.ollama import _error_text, _headers, _read_body, encode_body
from ..collectors.openai_api import (
    FAILURE_CONNECTION,
    FAILURE_HTTP_STATUS,
    FAILURE_PROVIDER_ERROR,
    FAILURE_STREAM_DECODE,
    FAILURE_STREAM_TRUNCATED,
    FAILURE_TIMEOUT,
    HTTPRequest,
    OpenAIStreamCollectorError,
    StreamingTransport,
    TransportConnectionError,
    TransportTimeout,
    _validate_endpoint,
    parse_endpoint,
)
from ..collectors.sse import SSEDecodeError, SSEDecoder
from .probes import EngineAuditError, Prompt, Sample, needle_found
from .runner import AuditConfig

CHAT_PATH = "/v1/chat/completions"
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_MAX_ERROR_BODY_BYTES = 64 * 1024
_MAX_LABEL_CHARS = 128
_API_SUFFIXES = ("/v1", "/api", "/api/v0", "/api/v1", CHAT_PATH)


def _number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


@dataclass(frozen=True)
class CompatAuditConfig(AuditConfig):
    """Settings for an engine reached through ``/v1/chat/completions``."""

    def check_engine_settings(self) -> None:
        try:
            _validate_endpoint(self.base_url)
        except (ValueError, OpenAIStreamCollectorError) as exc:
            raise EngineAuditError(str(exc).replace("endpoint", "server URL")) from None
        parts = parse_endpoint(self.base_url)
        if parts.query or parts.fragment:
            raise EngineAuditError("server URL must not contain a query or fragment")
        if parts.path.rstrip("/").endswith(_API_SUFFIXES):
            raise EngineAuditError(
                "give the server root, for example http://127.0.0.1:8080, not "
                f"an API path; the audit adds {CHAT_PATH}"
            )
        if not isinstance(self.model, str) or not self.model.strip():
            raise EngineAuditError("--model must name a model")
        if self.model != self.model.strip() or any(
            ord(char) < 0x20 or ord(char) == 0x7F for char in self.model
        ):
            raise EngineAuditError(
                "--model must not have surrounding spaces or control characters"
            )
        tokens = self.max_output_tokens
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise EngineAuditError("--max-output-tokens must be a positive integer")
        if self.num_ctx is not None and (
            isinstance(self.num_ctx, bool)
            or not isinstance(self.num_ctx, int)
            or self.num_ctx < 1
        ):
            raise EngineAuditError("--num-ctx must be an integer of at least 1")
        timeout = self.request_timeout_seconds
        if not _number(timeout) or not math.isfinite(timeout) or timeout <= 0:
            raise EngineAuditError("--request-timeout must be a positive number")

    @property
    def chat_url(self) -> str:
        return self.base_url.rstrip("/") + CHAT_PATH

    def request(self) -> dict[str, Any]:
        """The sampling fields every request sends."""
        return {"max_tokens": self.max_output_tokens, "temperature": 0, "seed": 0}

    def to_dict(self) -> dict[str, Any]:
        return {
            "api": f"POST {self.chat_url}",
            "request": self.request(),
            **self.audit_settings(),
        }


def _label(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value[:_MAX_LABEL_CHARS]


def _count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


@dataclass
class _Reply:
    start: float
    status: int | None = None
    failure: str | None = None
    error: str | None = None
    first_output_at: float | None = None
    text: list[str] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Mapping[str, Any] | None = None
    fingerprint: str | None = None
    choices_seen: bool = False
    done: bool = False

    def fail(self, category: str, message: str) -> None:
        if self.failure is None:
            self.failure = category
            self.error = message

    def handle(self, payload: Any, now: float, *, key: str) -> None:
        """One chunk, or the whole response. ``key`` is delta or message."""
        if not isinstance(payload, dict):
            self.fail(FAILURE_STREAM_DECODE, "a response chunk was not a JSON object")
            return
        if "error" in payload:
            self.fail(FAILURE_PROVIDER_ERROR, _error_text(payload["error"], None))
            return
        self.fingerprint = _label(payload.get("system_fingerprint")) or (
            self.fingerprint
        )
        usage = payload.get("usage")
        if isinstance(usage, dict):
            self.usage = usage
        choices = payload.get("choices", [])
        if not isinstance(choices, list):
            self.fail(FAILURE_STREAM_DECODE, "choices was not a list")
            return
        if not choices:
            return
        choice = choices[0]
        piece = choice.get(key) if isinstance(choice, dict) else None
        if not isinstance(choice, dict) or not isinstance(piece, (dict, type(None))):
            self.fail(FAILURE_STREAM_DECODE, "a choice had an unexpected shape")
            return
        self.choices_seen = True
        piece = piece or {}
        content = piece.get("content")
        reasoning = piece.get("reasoning", piece.get("reasoning_content"))
        texts = (content, reasoning)
        if any(value is not None and not isinstance(value, str) for value in texts):
            self.fail(FAILURE_STREAM_DECODE, "a choice had an unexpected shape")
            return
        if (content or reasoning) and self.first_output_at is None:
            self.first_output_at = now
        if content:
            self.text.append(content)
        self.finish_reason = _label(choice.get("finish_reason")) or self.finish_reason

    def ms(self, at: float | None) -> float | None:
        return None if at is None else max(0.0, at - self.start) * 1000.0


@dataclass(frozen=True)
class Exchange:
    """One request: the audit's sample and the response fingerprint."""

    sample: Sample
    fingerprint: str | None


class ChatClient:
    def __init__(
        self,
        config: CompatAuditConfig,
        *,
        transport: StreamingTransport,
        clock: Callable[[], float],
    ) -> None:
        self.config = config
        self.transport = transport
        self.clock = clock

    def body(self, text: str, *, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": text}],
            **self.config.request(),
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def send(self, prompt: Prompt, predicted: float | None, *, timed: bool) -> Exchange:
        request = HTTPRequest(
            url=self.config.chat_url,
            method="POST",
            headers=_headers(
                None, accept="text/event-stream" if timed else "application/json"
            ),
            body=encode_body(self.body(prompt.text, stream=timed)),
            timeout_seconds=self.config.request_timeout_seconds,
        )
        reply = _Reply(start=self.clock())
        try:
            response = self.transport.open_stream(request)
        except TransportTimeout:
            reply.fail(FAILURE_TIMEOUT, "the request timed out before a response")
        except TransportConnectionError:
            reply.fail(FAILURE_CONNECTION, "the server could not be reached")
        else:
            try:
                reply.status = response.status_code
                if reply.status != 200:
                    _http_error(reply, _read_body(response, _MAX_ERROR_BODY_BYTES))
                elif timed:
                    self._read_stream(response, reply)
                else:
                    self._read_whole(response, reply)
            except TransportTimeout:
                reply.fail(FAILURE_TIMEOUT, "the response exceeded the request timeout")
            except TransportConnectionError:
                reply.fail(FAILURE_CONNECTION, "the connection failed mid-response")
            except SSEDecodeError as exc:
                reply.fail(FAILURE_STREAM_DECODE, str(exc))
            finally:
                response.close()
        text = "".join(reply.text)
        usage = reply.usage or {}
        details = usage.get("prompt_tokens_details")
        ok = reply.failure is None
        sample = Sample(
            prompt_sha256=prompt.sha256,
            units=prompt.units,
            predicted_tokens=predicted,
            http_status=reply.status,
            failure=reply.failure,
            error=reply.error,
            ttft_ms=reply.ms(reply.first_output_at) if timed else None,
            prompt_tokens=_count(usage.get("prompt_tokens")) if ok else None,
            cached_tokens=(
                _count(details.get("cached_tokens"))
                if ok and isinstance(details, dict)
                else None
            ),
            prompt_eval_ms=None,
            done_reason=reply.finish_reason,
            needle_found=needle_found(prompt.code, text) if ok and text else None,
        )
        return Exchange(sample, reply.fingerprint)

    def _read_whole(self, response: Any, reply: _Reply) -> None:
        data = _read_body(response, _MAX_RESPONSE_BYTES + 1)
        if len(data) > _MAX_RESPONSE_BYTES:
            reply.fail(FAILURE_STREAM_DECODE, "the response was too large")
            return
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            reply.fail(FAILURE_STREAM_DECODE, "the response was not JSON")
            return
        reply.handle(payload, self.clock(), key="message")
        if reply.failure is None and not reply.choices_seen:
            reply.fail(FAILURE_STREAM_DECODE, "the response had no choices")

    def _read_stream(self, response: Any, reply: _Reply) -> None:
        decoder = SSEDecoder()

        def take(events: Any) -> bool:
            for event in events:
                if event.data.strip() == "[DONE]":
                    reply.done = True
                    return True
                try:
                    payload = json.loads(event.data)
                except json.JSONDecodeError:
                    reply.fail(FAILURE_STREAM_DECODE, "a stream event was not JSON")
                    return True
                reply.handle(payload, self.clock(), key="delta")
                if reply.failure is not None:
                    return True
            return False

        for chunk in response.iter_bytes():
            if take(decoder.feed(chunk)):
                return
        if take(decoder.close()):
            return
        reply.fail(FAILURE_STREAM_TRUNCATED, "the stream ended before [DONE]")


def _http_error(reply: _Reply, body: bytes) -> None:
    detail = "no error message"
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict) and "error" in payload:
        detail = _error_text(payload["error"], None)
    reply.fail(FAILURE_HTTP_STATUS, f"HTTP {reply.status}: {detail}")
