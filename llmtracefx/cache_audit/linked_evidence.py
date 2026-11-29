"""Hash-indexed linked evidence stored beside, never inside, a cache-audit bundle.

``verify_bundle`` rejects any file it does not own, so optional deeper evidence
(vLLM KV event captures, profiler artifacts) lives in a separate directory. The
index in that directory records a digest of every file and, optionally, the
verified run_id and ``audit-manifest.json`` digest of the bundle it supports.
Linked evidence is never claim eligible on its own.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from llmtracefx.evidence.core import canonical_json

from .bundle import verify_bundle

LINKED_EVIDENCE_INDEX = "linked-evidence.json"
LINKED_EVIDENCE_SCHEMA_VERSION = "1"
LINKED_EVIDENCE_KIND = "llmtracefx_cache_audit_linked_evidence"
LINKED_EVIDENCE_LIMITATIONS = (
    "linked evidence is not claim eligible and does not change bundle verdicts",
    "the bundle link proves which verified bundle the files were filed against, "
    "not that they were captured during that run",
)


class LinkedEvidenceError(ValueError):
    """Linked evidence is missing, altered, or linked to a different bundle."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(path: Path) -> Path:
    return path.resolve(strict=False)


def ensure_outside_bundle(output_dir: Path, bundle: Path | None) -> None:
    if bundle is None:
        return
    output = _resolve(output_dir)
    root = _resolve(bundle)
    if output == root or root in output.parents:
        raise LinkedEvidenceError(
            "linked evidence must be written outside the bundle directory"
        )


def bundle_link(bundle: Path) -> dict[str, Any]:
    """Verify ``bundle`` and return the identity recorded in the index."""

    result = verify_bundle(bundle)
    return {
        "run_id": result["run_id"],
        "audit_manifest_sha256": sha256_file(bundle / "audit-manifest.json"),
    }


def _list_files(output_dir: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        relative = path.relative_to(output_dir).as_posix()
        if path.is_symlink():
            raise LinkedEvidenceError(f"linked evidence contains a symlink: {relative}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise LinkedEvidenceError(f"not a regular file: {relative}")
        if relative == LINKED_EVIDENCE_INDEX:
            continue
        entries.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return entries


def _read_index(output_dir: Path) -> dict[str, Any] | None:
    path = output_dir / LINKED_EVIDENCE_INDEX
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_file():
        raise LinkedEvidenceError(f"{LINKED_EVIDENCE_INDEX} must be a regular file")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LinkedEvidenceError(
            f"cannot read {LINKED_EVIDENCE_INDEX}: {exc}"
        ) from exc
    keys = {
        "schema_version",
        "kind",
        "claim_eligible",
        "bundle",
        "files",
        "limitations",
    }
    if not isinstance(value, dict) or set(value) != keys:
        raise LinkedEvidenceError(f"{LINKED_EVIDENCE_INDEX} has unexpected fields")
    if (
        value["schema_version"] != LINKED_EVIDENCE_SCHEMA_VERSION
        or value["kind"] != LINKED_EVIDENCE_KIND
        or value["claim_eligible"] is not False
        or not isinstance(value["files"], list)
    ):
        raise LinkedEvidenceError(f"unsupported {LINKED_EVIDENCE_INDEX}")
    link = value["bundle"]
    if link is not None and (
        not isinstance(link, dict)
        or set(link) != {"run_id", "audit_manifest_sha256"}
        or not all(isinstance(item, str) for item in link.values())
    ):
        raise LinkedEvidenceError(f"{LINKED_EVIDENCE_INDEX} bundle link is malformed")
    return value


def check_linkable(output_dir: Path, *, bundle: Path | None = None) -> None:
    """Refuse, before anything is written, an output that cannot be indexed.

    An existing index must be well formed, must still match the files on disk
    (so a new capture cannot launder earlier tampering), and must not be linked
    to a different bundle.
    """

    ensure_outside_bundle(output_dir, bundle)
    existing = _read_index(output_dir) if output_dir.is_dir() else None
    if existing is not None and _list_files(output_dir) != existing["files"]:
        raise LinkedEvidenceError(
            "existing linked evidence no longer matches its index; run "
            "verify-linked-evidence"
        )
    if bundle is None:
        return
    link = bundle_link(bundle)
    if existing is not None and existing["bundle"] not in (None, link):
        raise LinkedEvidenceError(
            "output directory is already linked to a different bundle"
        )


def write_linked_evidence_index(
    output_dir: Path, *, bundle: Path | None = None
) -> dict[str, Any]:
    """(Re)write the index over every file in ``output_dir``.

    A bundle link recorded by an earlier capture is kept. Linking the same
    directory to a different bundle is refused.
    """

    ensure_outside_bundle(output_dir, bundle)
    existing = _read_index(output_dir)
    link = None if existing is None else existing["bundle"]
    if bundle is not None:
        new_link = bundle_link(bundle)
        if link is not None and link != new_link:
            raise LinkedEvidenceError(
                "output directory is already linked to a different bundle"
            )
        link = new_link
    index = {
        "schema_version": LINKED_EVIDENCE_SCHEMA_VERSION,
        "kind": LINKED_EVIDENCE_KIND,
        "claim_eligible": False,
        "bundle": link,
        "files": _list_files(output_dir),
        "limitations": list(LINKED_EVIDENCE_LIMITATIONS),
    }
    (output_dir / LINKED_EVIDENCE_INDEX).write_text(
        canonical_json(index), encoding="utf-8"
    )
    return index


def verify_linked_evidence(
    output_dir: Path, *, bundle: Path | None = None
) -> dict[str, Any]:
    """Re-hash every file and, when given, re-verify the linked bundle."""

    if not output_dir.is_dir() or output_dir.is_symlink():
        raise LinkedEvidenceError("linked evidence must be a regular directory")
    index = _read_index(output_dir)
    if index is None:
        raise LinkedEvidenceError(f"missing {LINKED_EVIDENCE_INDEX}")
    actual = _list_files(output_dir)
    if actual != index["files"]:
        recorded = {item.get("path"): item for item in index["files"]}
        observed = {item["path"]: item for item in actual}
        changed = sorted(
            path
            for path in set(recorded) | set(observed)
            if recorded.get(path) != observed.get(path)
        )
        raise LinkedEvidenceError(f"linked evidence files changed: {changed}")
    if bundle is not None:
        ensure_outside_bundle(output_dir, bundle)
        if index["bundle"] is None:
            raise LinkedEvidenceError("linked evidence is not linked to a bundle")
        if bundle_link(bundle) != index["bundle"]:
            raise LinkedEvidenceError(
                "linked evidence was filed against another bundle"
            )
    return {
        "verified": True,
        "files": len(actual),
        "bundle": index["bundle"],
        "bundle_verified": bundle is not None,
        "claim_eligible": False,
    }
