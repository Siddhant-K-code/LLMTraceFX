"""The providers file: who to compare, under which pinned sampling.

A verification compares several endpoints that claim to serve the same
model. The file names a reference and one or more candidates, and pins
the sampling parameters once for all of them, because a comparison in
which two providers sampled differently measures the sampling and not the
deployment. Per-provider sampling keys are refused for the same reason.

Example (YAML; the same structure works as JSON)::

    schema_version: 1
    model_id: z-ai/glm-5.3
    reference: zai
    sampling:
      temperature: 0
      seed: 7
    providers:
      - label: zai
        profile: z.ai
        model_id: glm-5.3
        price_per_million: {input: 0.6, output: 2.2}
      - label: openrouter-deepinfra
        profile: openrouter
        routing: {order: [deepinfra], allow_fallbacks: false}
        price_per_million: {input: 0.6, output: 2.2}

Nothing here reads a credential. ``api_key_env`` names the environment
variable that holds one, exactly as ``workloads run-api --api-key-env``
does, and no diagnostic echoes it.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from ...extras import extra_install_hint
from ..collectors.openai_api import (
    OpenAIStreamCollectorError,
    ProviderExtensions,
    ProviderRouting,
    redact_text_for_dry_run,
)
from ..workloads.api_profiles import APIProfileError, profile_by_name
from ..workloads.api_verify import APIBinding, APIVerifyError

CONFIG_SCHEMA_VERSION = 1

_LABEL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")

_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "model_id",
        "reference",
        "sampling",
        "system_prompt",
        "providers",
    }
)
_SAMPLING_KEYS = frozenset({"temperature", "top_p", "seed", "reasoning_effort"})
_PROVIDER_KEYS = frozenset(
    {
        "label",
        "profile",
        "provider",
        "endpoint",
        "api_key_env",
        "model_id",
        "model_revision",
        "routing",
        "price_per_million",
    }
)
_ROUTING_KEYS = frozenset({"order", "allow_fallbacks", "require_parameters"})
_PRICE_KEYS = frozenset({"input", "output"})


class VerifyProviderConfigError(ValueError):
    """The providers file cannot be used as written."""


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens, used only to bound a run's cost up front."""

    input_per_million: Decimal
    output_per_million: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "input_per_million": str(self.input_per_million),
            "output_per_million": str(self.output_per_million),
        }


@dataclass(frozen=True)
class ProviderSpec:
    """One endpoint under test, with its binding fully resolved."""

    label: str
    binding: APIBinding
    pricing: Pricing | None

    def to_dict(self) -> dict[str, Any]:
        routing = self.binding.extensions.routing
        return {
            "label": self.label,
            "provider": self.binding.provider,
            "model_id": self.binding.model_id,
            "model_revision": self.binding.model_revision,
            "routing": (
                None
                if routing is None
                else {
                    "order": list(routing.order),
                    "allow_fallbacks": routing.allow_fallbacks,
                    "require_parameters": routing.require_parameters,
                }
            ),
            "pricing": None if self.pricing is None else self.pricing.to_dict(),
        }


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_p: float | None = None
    seed: int | None = None
    reasoning_effort: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "reasoning_effort": self.reasoning_effort,
        }


@dataclass(frozen=True)
class VerifyProviderConfig:
    """A validated providers file."""

    reference: str
    sampling: Sampling
    providers: tuple[ProviderSpec, ...]
    """Reference first, then candidates in file order."""

    @property
    def candidates(self) -> tuple[ProviderSpec, ...]:
        return self.providers[1:]

    def provider(self, label: str) -> ProviderSpec:
        for spec in self.providers:
            if spec.label == label:
                return spec
        raise KeyError(label)

    @classmethod
    def from_file(
        cls, path: str | Path, *, environ: Mapping[str, str] | None = None
    ) -> VerifyProviderConfig:
        config_path = Path(path)
        try:
            text = config_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise VerifyProviderConfigError(
                f"cannot read providers file {config_path}: {exc}"
            ) from exc
        suffix = config_path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore[import-untyped]
            except ImportError as exc:
                raise VerifyProviderConfigError(
                    "a YAML providers file requires PyYAML from the optional "
                    f"'yaml' extra. Install it with {extra_install_hint('yaml')}, "
                    "or use a .json providers file, which needs nothing"
                ) from exc
            try:
                data = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise VerifyProviderConfigError(
                    f"invalid YAML in {config_path}: {exc}"
                ) from exc
        elif suffix == ".json":
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise VerifyProviderConfigError(
                    f"invalid JSON in {config_path}: {exc}"
                ) from exc
        else:
            raise VerifyProviderConfigError(
                f"unsupported providers file extension '{suffix}' "
                "(use .json, .yaml or .yml)"
            )
        return cls.from_dict(data, environ=environ)

    @classmethod
    def from_dict(
        cls, data: Any, *, environ: Mapping[str, str] | None = None
    ) -> VerifyProviderConfig:
        """Validate a parsed providers file.

        ``environ`` is read only to scrub the configured credentials out of
        a diagnostic, never to check that they are set.
        """
        resolved_environ = os.environ if environ is None else environ
        root = _mapping(data, "the providers file", _TOP_LEVEL_KEYS)
        version = root.get("schema_version")
        if version != CONFIG_SCHEMA_VERSION or isinstance(version, bool):
            raise VerifyProviderConfigError(
                f"schema_version must be {CONFIG_SCHEMA_VERSION}"
            )

        default_model = _optional_text(root, "model_id", "model_id")
        system_prompt = root.get("system_prompt")
        if system_prompt is not None and (
            not isinstance(system_prompt, str) or not system_prompt.strip()
        ):
            raise VerifyProviderConfigError("system_prompt must be non-empty text")

        if "sampling" not in root:
            raise VerifyProviderConfigError(
                "sampling is required and must pin at least temperature, so "
                "every provider is asked to sample the same way"
            )
        sampling = _sampling(root["sampling"])

        raw_providers = root.get("providers")
        if not isinstance(raw_providers, list) or len(raw_providers) < 2:
            raise VerifyProviderConfigError(
                "providers must list at least two endpoints: a reference and "
                "one candidate (list the reference twice to measure run-to-run "
                "noise)"
            )
        specs = [
            _provider(
                raw,
                index=index,
                default_model=default_model,
                sampling=sampling,
                system_prompt=system_prompt,
                environ=resolved_environ,
            )
            for index, raw in enumerate(raw_providers)
        ]
        labels = [spec.label for spec in specs]
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        if duplicates:
            raise VerifyProviderConfigError(
                f"provider labels must be unique; repeated: {', '.join(duplicates)}"
            )

        reference = root.get("reference", labels[0])
        if not isinstance(reference, str) or reference not in labels:
            raise VerifyProviderConfigError(
                "reference must be the label of one listed provider"
            )
        ordered = [specs[labels.index(reference)]] + [
            spec for spec in specs if spec.label != reference
        ]
        return cls(reference=reference, sampling=sampling, providers=tuple(ordered))

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "sampling": self.sampling.to_dict(),
            "providers": [spec.to_dict() for spec in self.providers],
        }


def _mapping(value: Any, where: str, allowed: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise VerifyProviderConfigError(f"{where} must be an object")
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise VerifyProviderConfigError(
            f"unknown key(s) in {where}: {', '.join(unknown)}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )
    return value


def _optional_text(data: Mapping[str, Any], key: str, where: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise VerifyProviderConfigError(f"{where} must be non-empty text")
    return value


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VerifyProviderConfigError(f"{where} must be a number")
    if not math.isfinite(value):
        raise VerifyProviderConfigError(f"{where} must be finite")
    return float(value)


def _sampling(value: Any) -> Sampling:
    data = _mapping(value, "sampling", _SAMPLING_KEYS)
    if "temperature" not in data:
        raise VerifyProviderConfigError(
            "sampling.temperature is required; an unpinned temperature lets "
            "each provider apply its own default"
        )
    seed = data.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise VerifyProviderConfigError("sampling.seed must be an integer")
    top_p = data.get("top_p")
    reasoning_effort = data.get("reasoning_effort")
    if reasoning_effort is not None and not isinstance(reasoning_effort, str):
        raise VerifyProviderConfigError("sampling.reasoning_effort must be text")
    return Sampling(
        temperature=_number(data["temperature"], "sampling.temperature"),
        top_p=None if top_p is None else _number(top_p, "sampling.top_p"),
        seed=seed,
        reasoning_effort=reasoning_effort,
    )


def _price(value: Any, where: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise VerifyProviderConfigError(f"{where} must be a number")
    try:
        price = Decimal(str(value))
    except InvalidOperation as exc:
        raise VerifyProviderConfigError(f"{where} must be a number") from exc
    if not price.is_finite() or price < 0:
        raise VerifyProviderConfigError(f"{where} must be a finite number >= 0")
    return price


def _routing(value: Any, where: str) -> ProviderRouting:
    data = _mapping(value, where, _ROUTING_KEYS)
    order = data.get("order", [])
    if not isinstance(order, list) or not all(
        isinstance(item, str) and item for item in order
    ):
        raise VerifyProviderConfigError(f"{where}.order must be a list of names")
    flags: dict[str, bool | None] = {}
    for key in ("allow_fallbacks", "require_parameters"):
        flag = data.get(key)
        if flag is not None and not isinstance(flag, bool):
            raise VerifyProviderConfigError(f"{where}.{key} must be true or false")
        flags[key] = flag
    return ProviderRouting(
        order=tuple(order),
        allow_fallbacks=flags["allow_fallbacks"],
        require_parameters=flags["require_parameters"],
    )


def _provider(
    value: Any,
    *,
    index: int,
    default_model: str | None,
    sampling: Sampling,
    system_prompt: str | None,
    environ: Mapping[str, str],
) -> ProviderSpec:
    where = f"providers[{index}]"
    if isinstance(value, Mapping):
        misplaced = sorted(key for key in value if key in _SAMPLING_KEYS)
        if misplaced:
            raise VerifyProviderConfigError(
                f"{where} sets {', '.join(misplaced)}; sampling is pinned once "
                "under the top-level sampling key so every provider is asked "
                "the same thing"
            )
    data = _mapping(value, where, _PROVIDER_KEYS)

    label = data.get("label")
    if not isinstance(label, str) or not _LABEL_PATTERN.match(label):
        raise VerifyProviderConfigError(
            f"{where}.label must be 1 to 64 characters of lower-case letters, "
            "digits, '.', '_' or '-', starting with a letter or digit"
        )
    where = f"provider '{label}'"

    profile = None
    if data.get("profile") is not None:
        if not isinstance(data["profile"], str):
            raise VerifyProviderConfigError(f"{where}: profile must be text")
        try:
            profile = profile_by_name(data["profile"])
        except APIProfileError as exc:
            raise VerifyProviderConfigError(f"{where}: {exc}") from exc

    provider = _optional_text(data, "provider", f"{where}: provider") or (
        profile.provider_label if profile else None
    )
    endpoint = _optional_text(data, "endpoint", f"{where}: endpoint") or (
        profile.endpoint if profile else None
    )
    api_key_env = _optional_text(data, "api_key_env", f"{where}: api_key_env") or (
        profile.credential_env_var if profile else None
    )
    model_id = _optional_text(data, "model_id", f"{where}: model_id") or default_model
    missing = [
        name
        for name, present in (
            ("provider", provider),
            ("endpoint", endpoint),
            ("api_key_env", api_key_env),
            ("model_id", model_id),
        )
        if not present
    ]
    if missing:
        raise VerifyProviderConfigError(
            f"{where} needs {', '.join(missing)} (directly, from a profile, or "
            "for model_id from the top-level default)"
        )
    assert provider and endpoint and api_key_env and model_id

    def scrubbed(exc: BaseException) -> str:
        # Collector messages may quote the endpoint, which is where a key
        # pasted by mistake would sit.
        credential = environ.get(api_key_env, "").strip()
        text = redact_text_for_dry_run(str(exc), credential or None)
        # Binding checks word their advice for `workloads run-api`.
        return text.replace("--api-key-env", "api_key_env")

    routing = None
    if data.get("routing") is not None:
        try:
            routing = _routing(data["routing"], f"{where}: routing")
        except OpenAIStreamCollectorError as exc:
            raise VerifyProviderConfigError(f"{where}: {scrubbed(exc)}") from exc

    pricing = None
    if data.get("price_per_million") is not None:
        prices = _mapping(
            data["price_per_million"], f"{where}: price_per_million", _PRICE_KEYS
        )
        if set(prices) != _PRICE_KEYS:
            raise VerifyProviderConfigError(
                f"{where}: price_per_million needs both input and output"
            )
        pricing = Pricing(
            input_per_million=_price(prices["input"], f"{where}: input price"),
            output_per_million=_price(prices["output"], f"{where}: output price"),
        )

    try:
        binding = APIBinding(
            provider=provider,
            endpoint=endpoint,
            model_id=model_id,
            credential_env_var=api_key_env,
            model_revision=_optional_text(
                data, "model_revision", f"{where}: model_revision"
            ),
            system_prompt=system_prompt,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            seed=sampling.seed,
            extensions=ProviderExtensions(
                reasoning_effort=sampling.reasoning_effort, routing=routing
            ),
        )
        binding.validate()
    except (APIVerifyError, OpenAIStreamCollectorError) as exc:
        raise VerifyProviderConfigError(f"{where}: {scrubbed(exc)}") from exc
    return ProviderSpec(label=label, binding=binding, pricing=pricing)
