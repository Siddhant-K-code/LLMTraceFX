"""Command-line interface for evidence-first cache auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from llmtracefx.evidence.core import canonical_json

from .adapters.base import CacheAuditAdapter
from .adapters.reference import ReferenceCacheAdapter
from .bundle import (
    CacheAuditBundleError,
    read_bundle,
    sanitize_bundle_records,
    verify_bundle,
    write_bundle,
)
from .demo import CLAIM_BOUNDARIES, build_demo
from .linked_evidence import (
    bundle_link,
    ensure_outside_bundle,
    verify_linked_evidence,
    write_linked_evidence_index,
)
from .runner import run_audit
from .schema import CacheConfig, PublicationMode, RequestSpec
from .workloads import adversarial_requests


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmtracefx-cache-audit",
        description=(
            "Verify cache identity, reuse, prompt work, timing, memory, and "
            "correctness without conflating them"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compile_parser = subparsers.add_parser(
        "compile", help="write the deterministic adversarial workload"
    )
    compile_parser.add_argument("--output", type=Path, required=True)
    compile_parser.add_argument("--block-size", type=int, default=4)

    demo_parser = subparsers.add_parser(
        "demo", help="build and print the deterministic public truth-auditor demo"
    )
    demo_parser.add_argument("--output-dir", type=Path, required=True)

    run_parser = subparsers.add_parser(
        "run", help="run a cache audit and write an evidence bundle"
    )
    run_parser.add_argument(
        "--backend", choices=("reference", "mlx"), default="reference"
    )
    run_parser.add_argument("--workload", type=Path, default=None)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--model-path", type=Path, default=None)
    run_parser.add_argument("--model-id", default=None)
    run_parser.add_argument("--tokenizer-id", default=None)
    run_parser.add_argument(
        "--publication-mode",
        choices=tuple(mode.value for mode in PublicationMode),
        default=PublicationMode.PRIVATE.value,
    )
    run_parser.add_argument("--seed", type=int, default=0)
    run_parser.add_argument("--max-entries", type=int, default=32)
    run_parser.add_argument("--max-bytes", type=int, default=1 << 30)

    verify_parser = subparsers.add_parser(
        "verify", help="verify a bundle entirely offline"
    )
    verify_parser.add_argument("bundle", type=Path)

    report_parser = subparsers.add_parser(
        "report", help="verify a bundle and return its deterministic report paths"
    )
    report_parser.add_argument("bundle", type=Path)

    sanitize_parser = subparsers.add_parser(
        "sanitize", help="create a public-redacted bundle"
    )
    sanitize_parser.add_argument("bundle", type=Path)
    sanitize_parser.add_argument("--output-dir", type=Path, required=True)

    capabilities_parser = subparsers.add_parser(
        "capabilities", help="show backend observations and refusal reasons"
    )
    capabilities_parser.add_argument(
        "--backend", choices=("reference", "mlx", "vllm"), required=True
    )

    kv_record_parser = subparsers.add_parser(
        "vllm-kv-record",
        help="record vLLM KV cache events as linked evidence (needs pyzmq)",
    )
    kv_record_parser.add_argument("--endpoint", required=True)
    kv_record_parser.add_argument("--topic", default="")
    kv_record_parser.add_argument("--replay-endpoint", default=None)
    kv_record_parser.add_argument("--replay-from", type=int, default=None)
    kv_record_parser.add_argument(
        "--bind",
        action="store_true",
        help="bind instead of connect, for publishers whose endpoint connects",
    )
    kv_record_parser.add_argument("--duration", type=float, default=30.0)
    kv_record_parser.add_argument("--max-batches", type=int, default=None)
    kv_record_parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="also keep raw frames, which contain token ids and block hashes",
    )
    kv_record_parser.add_argument("--strict", action="store_true")
    kv_record_parser.add_argument("--output-dir", type=Path, required=True)
    kv_record_parser.add_argument("--bundle", type=Path, default=None)

    kv_decode_parser = subparsers.add_parser(
        "vllm-kv-decode",
        help="rebuild KV event evidence offline from a kept raw frame log",
    )
    kv_decode_parser.add_argument("--frames", type=Path, required=True)
    kv_decode_parser.add_argument("--topic", default="")
    kv_decode_parser.add_argument("--strict", action="store_true")
    kv_decode_parser.add_argument("--output-dir", type=Path, required=True)
    kv_decode_parser.add_argument("--bundle", type=Path, default=None)

    profile_parser = subparsers.add_parser(
        "vllm-profile-capture",
        help="capture vLLM profiler artifacts as linked evidence",
    )
    profile_parser.add_argument("--profile-dir", type=Path, required=True)
    profile_parser.add_argument("--output-dir", type=Path, required=True)
    profile_parser.add_argument(
        "--base-url",
        default=None,
        help="vLLM server URL; when set, start and stop a profiling session",
    )
    profile_parser.add_argument("--duration", type=float, default=10.0)
    profile_parser.add_argument("--prefix", default=None)
    profile_parser.add_argument("--timeout", type=float, default=600.0)
    profile_parser.add_argument("--settle", type=float, default=2.0)
    profile_parser.add_argument("--bundle", type=Path, default=None)

    linked_parser = subparsers.add_parser(
        "verify-linked-evidence",
        help="re-hash linked evidence and optionally re-verify its bundle",
    )
    linked_parser.add_argument("evidence_dir", type=Path)
    linked_parser.add_argument("--bundle", type=Path, default=None)
    return parser


def _check_bundle_link(output_dir: Path, bundle: Path | None) -> None:
    """Fail before capturing when the bundle cannot be linked."""

    if bundle is not None:
        ensure_outside_bundle(output_dir, bundle)
        bundle_link(bundle)


def _kv_result(summary: dict[str, Any], index: dict[str, Any]) -> dict[str, Any]:
    counts = summary["counts"]
    return {
        "recorded": True,
        "claim_eligible": False,
        "batches": counts["batches"],
        "events_by_type": counts["events_by_type"],
        "sequence_gaps": counts["sequence_gaps"],
        "decode_errors": len(counts["decode_errors"]),
        "bundle": index["bundle"],
    }


def _load_workload(path: Path | None) -> tuple[RequestSpec, ...]:
    if path is None:
        return adversarial_requests()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read workload: {exc}") from exc
    if not isinstance(value, dict) or set(value) != {"schema_version", "requests"}:
        raise ValueError("workload must contain only schema_version and requests")
    if value["schema_version"] != "2" or not isinstance(value["requests"], list):
        raise ValueError("unsupported workload schema")
    return tuple(RequestSpec.from_dict(item) for item in value["requests"])


def _capabilities(backend: str) -> dict[str, object]:
    if backend == "reference":
        return ReferenceCacheAdapter().capabilities().to_dict()
    if backend == "mlx":
        from .adapters.mlx import ProductionMLXRuntime, check_mlx_capabilities

        return check_mlx_capabilities(ProductionMLXRuntime()).to_dict()
    from .adapters.vllm import VLLMCapabilityConfig, assess_vllm_capabilities

    return assess_vllm_capabilities(VLLMCapabilityConfig.from_environment()).to_dict()


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "compile":
        requests = adversarial_requests(block_size=args.block_size)
        payload = {
            "schema_version": "2",
            "requests": [request.to_dict() for request in requests],
        }
        if args.output.exists():
            raise ValueError(f"output already exists: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(canonical_json(payload), encoding="utf-8")
        return {"compiled": True, "requests": len(requests), "output": str(args.output)}

    if args.command == "demo":
        result = build_demo(args.output_dir)
        print("LLMTraceFX KV-cache truth auditor demo")
        print(result["table"])
        print()
        print(f"Bundle: {args.output_dir / 'bundle'}")
        print(f"Machine-readable: {args.output_dir / 'truth-table.json'}")
        print(
            "Standalone verifier: uv run --offline --no-sync python -I "
            f"{args.output_dir / 'bundle' / 'evidence_bundle.py'} "
            f"verify --public-dir {args.output_dir / 'bundle'} --package-root ."
        )
        print(f"Claim boundary: {CLAIM_BOUNDARIES[0]}")
        print(f"Unsupported: {CLAIM_BOUNDARIES[1]}")
        return {}

    if args.command == "run":
        if args.publication_mode == PublicationMode.PUBLIC_REDACTED.value:
            raise ValueError(
                "direct public_redacted runs are refused: run privately, verify the "
                "private bundle, then use `llmtracefx-cache-audit sanitize`"
            )
        requests = _load_workload(args.workload)
        adapter: CacheAuditAdapter
        if args.backend == "reference":
            adapter = ReferenceCacheAdapter(
                max_entries=args.max_entries,
                max_bytes=args.max_bytes,
            )
            backend_version = "1"
            model_id = args.model_id or "synthetic-tiny-model"
            tokenizer_id = args.tokenizer_id or "integer-tokenizer-v1"
            model_artifact_digest = None
            cache_type = "token_trie"
        else:
            if args.model_path is None:
                raise ValueError("--model-path is required for the MLX backend")
            if args.model_id is None or args.tokenizer_id is None:
                raise ValueError(
                    "--model-id and --tokenizer-id are required for the MLX backend"
                )
            from .adapters.mlx import (
                REQUIRED_MLX_LM_VERSION,
                MLXLocalCacheAdapter,
            )

            adapter = MLXLocalCacheAdapter(
                model_path=args.model_path,
                max_cache_entries=args.max_entries,
                max_cache_bytes=args.max_bytes,
            )
            backend_version = REQUIRED_MLX_LM_VERSION
            model_id = args.model_id
            tokenizer_id = args.tokenizer_id
            model_artifact_digest = adapter.model_artifact_digest
            cache_type = "mlx_lru_prompt_cache"
        manifest, records = run_audit(
            adapter=adapter,
            requests=requests,
            cache_config=CacheConfig(
                namespace_id="synthetic-namespaces",
                cache_type=cache_type,
                max_entries=args.max_entries,
                max_bytes=args.max_bytes,
            ),
            output_dir=args.output_dir,
            backend_version=backend_version,
            model_id=model_id,
            tokenizer_id=tokenizer_id,
            model_artifact_digest=model_artifact_digest,
            publication_mode=PublicationMode(args.publication_mode),
            seed=args.seed,
        )
        return {
            "completed": True,
            "run_id": manifest.run_id,
            "requests": len(records),
            "output_dir": str(args.output_dir),
        }

    if args.command == "verify":
        return {"verified": True, **verify_bundle(args.bundle)}

    if args.command == "report":
        result = verify_bundle(args.bundle)
        return {
            "verified": True,
            **result,
            "html": str(args.bundle / "report.html"),
            "reuse_svg": str(args.bundle / "reuse-alignment.svg"),
        }

    if args.command == "sanitize":
        manifest, records = read_bundle(args.bundle)
        if manifest.publication_mode is not PublicationMode.PRIVATE:
            raise ValueError("sanitize requires a verified private source bundle")
        public_manifest, public_records = sanitize_bundle_records(manifest, records)
        write_bundle(args.output_dir, public_manifest, public_records)
        result = verify_bundle(args.output_dir)
        return {"sanitized": True, "verified": True, **result}

    if args.command in ("vllm-kv-record", "vllm-kv-decode"):
        from .vllm_events import (
            KVEventCapture,
            KVEventSubscriber,
            ensure_no_capture,
            read_frames_file,
        )

        ensure_no_capture(args.output_dir)
        _check_bundle_link(args.output_dir, args.bundle)
        if args.command == "vllm-kv-record":
            capture = KVEventCapture(
                topic=args.topic,
                strict=args.strict,
                keep_frames=args.keep_frames,
                expected_first_sequence=args.replay_from,
            )
            KVEventSubscriber(
                endpoint=args.endpoint,
                capture=capture,
                replay_endpoint=args.replay_endpoint,
                bind=args.bind,
            ).run(
                duration_s=args.duration,
                max_batches=args.max_batches,
                replay_from=args.replay_from,
            )
            source: dict[str, Any] = {
                "mode": "live",
                "endpoint": args.endpoint,
                "replay_endpoint": args.replay_endpoint,
                "bind": args.bind,
            }
        else:
            capture = KVEventCapture(topic=args.topic, strict=args.strict)
            for origin, frames in read_frames_file(args.frames):
                capture.add_frames(frames, source=origin)
            source = {"mode": "frames_file", "frames_file": args.frames.name}
        summary = capture.write(args.output_dir, source=source)
        index = write_linked_evidence_index(args.output_dir, bundle=args.bundle)
        return _kv_result(summary, index)

    if args.command == "vllm-profile-capture":
        from .vllm_profiler import capture_profiler_artifacts

        _check_bundle_link(args.output_dir, args.bundle)
        manifest = capture_profiler_artifacts(
            profile_dir=args.profile_dir,
            output_dir=args.output_dir,
            base_url=args.base_url,
            duration_s=args.duration,
            profile_prefix=args.prefix,
            timeout_s=args.timeout,
            settle_s=args.settle,
        )
        index = write_linked_evidence_index(args.output_dir, bundle=args.bundle)
        return {
            "captured": True,
            "claim_eligible": False,
            "mode": manifest["mode"],
            "artifacts": len(manifest["artifacts"]),
            "bundle": index["bundle"],
        }

    if args.command == "verify-linked-evidence":
        return verify_linked_evidence(args.evidence_dir, bundle=args.bundle)

    return _capabilities(args.backend)


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
    except (CacheAuditBundleError, OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        raise SystemExit(2) from exc
    if result:
        print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
