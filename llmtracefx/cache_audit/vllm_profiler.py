"""Optional capture of vLLM profiler artifacts as linked cache-audit evidence.

Pinned to vLLM commit ``1ae1b64807ff6be2a0d3f942dbad0a59a663a02a``:

* ``POST /start_profile`` takes an optional JSON body with ``profile_prefix``,
  ``delay_iterations``, ``max_iterations`` and ``profiler_kwargs``.
  ``POST /stop_profile`` stops and flushes. Both routes exist only when the
  server runs with ``--profiler-config``.
* Torch workers write ``<rank>.<id>.pt.trace.json.gz`` and
  ``<rank>.profiler_out.txt`` under ``torch_profiler_dir``. Proton writes
  ``proton_<rank>_..._run0.<format>`` under ``proton_profiler_dir``. A
  ``profile_prefix`` is prepended as ``<prefix>_``.

The server writes these files on its own filesystem. Capture therefore needs
the profiler directory to be visible locally, for example on the same host or
through a shared mount. Files are attributed to a session by comparing the
directory before and after, not by engine attestation.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llmtracefx.evidence.core import canonical_json

from .linked_evidence import sha256_file
from .vllm_events import VLLM_KV_EVENTS_COMMIT

_SOURCE = f"https://github.com/vllm-project/vllm/blob/{VLLM_KV_EVENTS_COMMIT}"
VLLM_PROFILER_SOURCES = (
    f"{_SOURCE}/vllm/config/profiler.py#L23-L37",
    f"{_SOURCE}/vllm/config/profiler.py#L66-L124",
    f"{_SOURCE}/vllm/entrypoints/serve/profile/api_router.py#L20-L68",
    f"{_SOURCE}/vllm/profiler/wrapper.py#L266-L378",
    f"{_SOURCE}/vllm/profiler/wrapper.py#L488-L620",
    f"{_SOURCE}/docs/contributing/profiling.md",
)
PROFILE_CAPTURE_FILE = "vllm-profile-capture.json"
PROFILER_SUBDIR = "profiler"
PROFILE_CAPTURE_SCHEMA_VERSION = "1"
PROFILE_CAPTURE_KIND = "vllm_profiler_capture"
PROFILE_LIMITATIONS = (
    "profiler artifacts are linked evidence; they do not prove cache reuse and "
    "are never claim eligible",
    "artifacts are attributed to the session by a directory diff, not by "
    "engine attestation",
    "capture needs the profiler directory on a filesystem shared with the "
    "vLLM server",
)
_PROTON_FORMATS = (".hatchet", ".hatchet_msgpack", ".chrome_trace")

HttpPost = Callable[[str, bytes | None, float], int]


def validate_profile_prefix(prefix: str | None) -> str | None:
    """Mirror vLLM ``validate_profile_prefix`` so bad prefixes fail locally."""

    if prefix is None:
        return None
    if (
        not 1 <= len(prefix) <= 128
        or not prefix.isascii()
        or not prefix[0].isalnum()
        or any(not (char.isalnum() or char in "._-") for char in prefix[1:])
    ):
        raise ValueError(
            "profile prefix must be 1-128 ASCII characters, start with a letter "
            "or number, and contain only letters, numbers, '.', '_', or '-'"
        )
    return prefix


def classify_artifact(name: str) -> str:
    if name.endswith((".pt.trace.json.gz", ".pt.trace.json")):
        return "torch_trace"
    if name.endswith(".profiler_out.txt"):
        return "torch_summary"
    if "proton_" in name and name.endswith(_PROTON_FORMATS):
        return "proton"
    return "other"


def _http_post(url: str, body: bytes | None, timeout_s: float) -> int:
    request = urllib.request.Request(url, data=body, method="POST")
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(
            request, timeout=timeout_s
        ) as response:  # noqa: S310
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"cannot reach {url}: {exc}") from exc


def _snapshot(profile_dir: Path) -> dict[str, tuple[int, int]]:
    state: dict[str, tuple[int, int]] = {}
    for root, _dirs, names in os.walk(profile_dir, followlinks=False):
        for name in names:
            path = Path(root) / name
            if path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
            state[path.relative_to(profile_dir).as_posix()] = (
                stat.st_size,
                stat.st_mtime_ns,
            )
    return state


def _matches(relative: str, prefix: str | None) -> bool:
    return prefix is None or f"{prefix}_" in relative.rsplit("/", 1)[-1]


def _post_ok(post: HttpPost, url: str, body: bytes | None, timeout_s: float) -> None:
    status = post(url, body, timeout_s)
    if not 200 <= status < 300:
        hint = " (another profiling session is active)" if status == 409 else ""
        raise RuntimeError(f"{url} returned HTTP {status}{hint}")


def capture_profiler_artifacts(
    *,
    profile_dir: Path,
    output_dir: Path,
    base_url: str | None = None,
    duration_s: float = 10.0,
    profile_prefix: str | None = None,
    timeout_s: float = 600.0,
    settle_s: float = 2.0,
    http_post: HttpPost | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Copy profiler artifacts into ``output_dir/profiler`` with digests.

    With ``base_url`` a profiling session is started and stopped, and only
    files that appear or change in ``profile_dir`` are captured once their
    sizes are stable. Without it, existing torch and proton artifacts are
    linked as they are.
    """

    validate_profile_prefix(profile_prefix)
    if not profile_dir.is_dir() or profile_dir.is_symlink():
        raise ValueError(f"profile directory not found: {profile_dir}")
    source_root = profile_dir.resolve()
    output_root = output_dir.resolve(strict=False)
    if (
        source_root == output_root
        or source_root in output_root.parents
        or output_root in source_root.parents
    ):
        raise ValueError("profile directory and output directory must not overlap")
    target = output_dir / PROFILER_SUBDIR
    if target.exists() or (output_dir / PROFILE_CAPTURE_FILE).exists():
        raise ValueError(f"profiler capture already exists in {output_dir}")
    post = http_post or _http_post

    if base_url is None:
        mode = "linked_existing"
        selected = sorted(
            relative
            for relative in _snapshot(profile_dir)
            if _matches(relative, profile_prefix)
            and classify_artifact(relative) != "other"
        )
    else:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base URL must start with http:// or https://")
        if duration_s < 0:
            raise ValueError("duration must not be negative")
        mode = "captured_session"
        root = base_url.rstrip("/")
        before = _snapshot(profile_dir)
        body = (
            None
            if profile_prefix is None
            else json.dumps({"profile_prefix": profile_prefix}).encode("utf-8")
        )
        _post_ok(post, f"{root}/start_profile", body, timeout_s)
        try:
            sleep(duration_s)
        finally:
            _post_ok(post, f"{root}/stop_profile", None, timeout_s)
        deadline = clock() + timeout_s
        previous: dict[str, tuple[int, int]] | None = None
        while True:
            current = {
                relative: state
                for relative, state in _snapshot(profile_dir).items()
                if before.get(relative) != state and _matches(relative, profile_prefix)
            }
            if current and current == previous:
                break
            if clock() >= deadline:
                if current:
                    raise RuntimeError("profiler artifacts did not stop changing")
                raise RuntimeError("no profiler artifacts appeared in the directory")
            previous = current
            sleep(settle_s)
        selected = sorted(current)

    if not selected:
        raise ValueError("no profiler artifacts found")
    artifacts = []
    for relative in selected:
        source = profile_dir / relative
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination, follow_symlinks=False)
        artifacts.append(
            {
                "path": f"{PROFILER_SUBDIR}/{relative}",
                "kind": classify_artifact(relative),
                "bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        )
    manifest = {
        "schema_version": PROFILE_CAPTURE_SCHEMA_VERSION,
        "kind": PROFILE_CAPTURE_KIND,
        "claim_eligible": False,
        "vllm_commit": VLLM_KV_EVENTS_COMMIT,
        "vllm_sources": list(VLLM_PROFILER_SOURCES),
        "mode": mode,
        "base_url": base_url,
        "profile_prefix": profile_prefix,
        "duration_s": duration_s if base_url is not None else None,
        "artifacts": artifacts,
        "limitations": list(PROFILE_LIMITATIONS),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / PROFILE_CAPTURE_FILE).write_text(
        canonical_json(manifest), encoding="utf-8"
    )
    return manifest
