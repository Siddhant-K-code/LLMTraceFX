"""``audit-engine``: check what a local inference engine silently changes."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from ..collectors._shared import atomic_write_text
from ..collectors.ollama import DEFAULT_BASE_URL as OLLAMA_BASE_URL
from ..collectors.openai_api import StreamingTransport, UrllibStreamingTransport
from .lmstudio import DEFAULT_BASE_URL as LMSTUDIO_BASE_URL
from .lmstudio import ENGINE as LMSTUDIO
from .lmstudio import LmStudioAuditConfig, LmStudioEngine
from .mlx_lm import DEFAULT_BASE_URL as MLX_LM_BASE_URL
from .mlx_lm import ENGINE as MLX_LM
from .mlx_lm import MlxLmAuditConfig, MlxLmEngine
from .ollama import ENGINE as OLLAMA
from .ollama import OllamaAuditConfig, OllamaEngine
from .probes import DEFAULT_MAX_WARM_RATIO, PROBES, EngineAuditError
from .report import REPORT_FILE_NAME, EngineAuditReport, render_text
from .runner import AuditConfig, EngineAdapter, run_audit

ENGINES: tuple[str, ...] = (OLLAMA, MLX_LM, LMSTUDIO)
DEFAULT_ENDPOINTS = {
    OLLAMA: OLLAMA_BASE_URL,
    MLX_LM: MLX_LM_BASE_URL,
    LMSTUDIO: LMSTUDIO_BASE_URL,
}
_CONFIGS: dict[str, type[AuditConfig]] = {
    OLLAMA: OllamaAuditConfig,
    MLX_LM: MlxLmAuditConfig,
    LMSTUDIO: LmStudioAuditConfig,
}


def add_audit_engine_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "audit-engine",
        help=(
            "Check whether a local engine honors the requested context, reuses "
            "its prompt cache and refuses an over-long prompt instead of "
            "silently cutting it"
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--engine", required=True, choices=ENGINES)
    parser.add_argument(
        "--endpoint",
        default=None,
        help=(
            f"Engine root URL (defaults: ollama {OLLAMA_BASE_URL}, mlx-lm "
            f"{MLX_LM_BASE_URL}, lmstudio {LMSTUDIO_BASE_URL})"
        ),
    )
    parser.add_argument("--model", required=True, help="Model name on the engine")
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help=(
            "Context length: requested per request on Ollama, the length the "
            "model was loaded with on LM Studio, not accepted for mlx-lm. "
            "Unset audits the engine's default; a small value such as 2048 "
            "keeps the overflow probe short"
        ),
    )
    parser.add_argument(
        "--probe",
        action="append",
        choices=PROBES,
        default=None,
        help="Probe to run; repeat for several (default all)",
    )
    parser.add_argument(
        "--pairs",
        type=int,
        default=3,
        help="Cold/warm request pairs for the prefix cache probe (default 3)",
    )
    parser.add_argument(
        "--max-warm-ratio",
        type=float,
        default=DEFAULT_MAX_WARM_RATIO,
        help=(
            "Median warm/cold TTFT at or below which the prompt cache counts as "
            f"reused (default {DEFAULT_MAX_WARM_RATIO:g})"
        ),
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=16,
        help="Output tokens per request (default 16)",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=65_536,
        help=(
            "Largest prompt any probe may send; a probe that needs more is "
            "reported inconclusive (default 65536)"
        ),
    )
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--output-dir", required=True)
    parser.set_defaults(func=cmd_audit_engine)
    return parser


def _config(args: argparse.Namespace) -> AuditConfig:
    return _CONFIGS[args.engine](
        model=args.model,
        base_url=args.endpoint or DEFAULT_ENDPOINTS[args.engine],
        num_ctx=args.num_ctx,
        probes=tuple(args.probe) if args.probe else PROBES,
        pairs=args.pairs,
        max_warm_ratio=args.max_warm_ratio,
        max_output_tokens=args.max_output_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        request_timeout_seconds=args.request_timeout,
    )


def _engine(config: AuditConfig, transport: StreamingTransport) -> EngineAdapter:
    clock = time.perf_counter
    if isinstance(config, OllamaAuditConfig):
        return OllamaEngine(config, transport=transport, clock=clock)
    if isinstance(config, MlxLmAuditConfig):
        return MlxLmEngine(config, transport=transport, clock=clock)
    if isinstance(config, LmStudioAuditConfig):
        return LmStudioEngine(config, transport=transport, clock=clock)
    raise EngineAuditError(f"no engine for {type(config).__name__}")


def _run(config: AuditConfig) -> EngineAuditReport:
    return run_audit(config, _engine(config, UrllibStreamingTransport()))


def cmd_audit_engine(args: argparse.Namespace) -> int:
    try:
        config = _config(args)
    except EngineAuditError as exc:
        print(f"Failed to configure the engine audit: {exc}", file=sys.stderr)
        return 1
    try:
        report = _run(config)
    except EngineAuditError as exc:
        print(f"Engine audit failed: {exc}", file=sys.stderr)
        return 1
    path = Path(args.output_dir) / REPORT_FILE_NAME
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(report.to_dict(), indent=2) + "\n")
    except OSError as exc:
        print(f"Failed to write the engine audit: {exc}", file=sys.stderr)
        return 1
    print(render_text(report))
    print(f"Report: {path}")
    return report.exit_code
