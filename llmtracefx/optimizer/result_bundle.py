"""Hash-bound result bundles for imported vLLM bench and AIPerf runs.

``export bundle`` packs the file a run was imported from, the imported
artifact, an environment manifest and, optionally, the benchmark command into
a directory or a deterministic ``.tar.gz``. ``manifest.json`` lists the size
and sha256 of every other file, and the bundle's identity is the sha256 of
``manifest.json``, so the same files give the same identity as a directory or
a tarball. ``verify bundle`` accepts only the exact tar stream ``export``
writes and refuses JSON that repeats a key, so every reader of a verified
bundle sees the same files and values.

``verify bundle`` re-checks every hash offline, re-imports the bundled source
with the installed LLMTraceFX and refuses unless the result equals the
bundled artifact. A bundle therefore cannot carry a number or a provenance
label that the importer would not have written: an imported number stays
labelled as imported and is never upgraded to measured.

A bundle proves that its files are intact and that the imported numbers are
what LLMTraceFX derives from the bundled source file. It does not prove that
the source file came from the run, hardware or command it describes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import secrets
import shlex
import shutil
import sys
import tarfile
import tempfile
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._artifact_io import (
    MAX_EVIDENCE_ARTIFACT_BYTES,
    MAX_METADATA_ARTIFACT_BYTES,
    ArtifactReadError,
    read_bounded_regular_bytes,
)
from .collectors._shared import atomic_write_bytes
from .importers import (
    AIPERF_RECORDS_TOOL,
    AIPERF_TOOL,
    VLLM_BENCH_TOOL,
    BenchmarkImportError,
    ImportedArtifactError,
    ImportedBenchmark,
    import_aiperf_records_file,
    import_benchmark_file,
    importer_version,
)
from .importers.artifact import (
    MAX_IMPORTED_ARTIFACT_BYTES,
    SLO_TARGETS,
    parse_json_document,
)
from .instruments.commands import redact_argv
from .manifest import EnvironmentManifest, collect_environment_manifest

BUNDLE_KIND = "llmtracefx.result_bundle"
BUNDLE_MANIFEST_KIND = "llmtracefx.result_bundle_manifest"
BUNDLE_SCHEMA_VERSION = "1"
MANIFEST_PATH = "manifest.json"
DESCRIPTOR_PATH = "bundle.json"
IMPORTED_PATH = "imported.json"
ENVIRONMENT_PATH = "environment.json"
INPUTS_DIR = "inputs"
BUNDLE_TOOLS = (VLLM_BENCH_TOOL, AIPERF_TOOL, AIPERF_RECORDS_TOOL)
ENVIRONMENT_SUPPLIED = "supplied"
ENVIRONMENT_EXPORT_HOST = "export_host"
USER_SUPPLIED = "user_supplied"

_METADATA_PATHS = (MANIFEST_PATH, DESCRIPTOR_PATH, ENVIRONMENT_PATH)
_MAX_FILES = 16
_MAX_BUNDLE_BYTES = (
    2 * MAX_EVIDENCE_ARTIFACT_BYTES
    + MAX_IMPORTED_ARTIFACT_BYTES
    + 4 * MAX_METADATA_ARTIFACT_BYTES
)
_MAX_COMMAND_BYTES = 16 * 1024
_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,99}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_BUNDLE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_VERSION = re.compile(r"[0-9][0-9A-Za-z.!+-]{0,63}")
_IMPORT_COMMANDS = {
    VLLM_BENCH_TOOL: "vllm-bench",
    AIPERF_TOOL: "aiperf",
    AIPERF_RECORDS_TOOL: "aiperf",
}
_ENVIRONMENT_FIELDS = (
    "collected_at",
    "os_name",
    "os_release",
    "architecture",
    "python_implementation",
    "python_version",
)


class BundleError(ValueError):
    """A bundle cannot be written, or it does not verify."""


@dataclass(frozen=True)
class BundleResult:
    """What ``export bundle`` wrote or ``verify bundle`` checked."""

    bundle_id: str
    file_count: int
    artifact: ImportedBenchmark
    environment: EnvironmentManifest
    environment_origin: str
    benchmark_command: tuple[str, ...] | None
    exporter_version: str | None
    checked_with: str | None

    def summary_lines(self) -> list[str]:
        artifact = self.artifact
        source = artifact.source
        lines = [
            f"  source {source.filename} from {source.tool} "
            f"{source.tool_version or '(version not recorded)'} sha256 "
            f"{source.sha256[:12]}; model {artifact.model_id}"
        ]
        if source.companion_filename is not None:
            lines.append(
                f"  summary {source.companion_filename} sha256 "
                f"{(source.companion_sha256 or '')[:12]}"
            )
        lines.append(
            f"  re-import with llmtracefx {self.checked_with or '(source tree)'} "
            f"matches {IMPORTED_PATH} (written by llmtracefx "
            f"{artifact.importer_version or '(source tree)'})"
        )
        for kind, items in (
            ("metrics", artifact.metrics.items()),
            ("totals", artifact.totals.items()),
        ):
            labels: dict[str, list[str]] = {}
            for name, item in items:
                labels.setdefault(item.provenance, []).append(name)
            for label, names in labels.items():
                lines.append(f"  {kind} labelled {label}: {', '.join(names)}")
        if artifact.conformance is None:
            lines.append("  conformance: not recorded")
        else:
            tripped = artifact.conformance.tripped
            lines.append(
                f"  conformance: {artifact.conformance.status}"
                + (f" ({', '.join(tripped)})" if tripped else "")
            )
        environment = self.environment
        described = (
            f"{environment.os_name} {environment.architecture}, Python "
            f"{environment.python_version}, collected {environment.collected_at}"
        )
        if self.environment_origin == ENVIRONMENT_SUPPLIED:
            lines.append(f"  environment: supplied by the exporter ({described})")
        else:
            lines.append(
                f"  environment: the exporting machine at export ({described}); "
                "not necessarily the benchmark host"
            )
        if self.benchmark_command is None:
            lines.append("  benchmark command: not recorded")
        else:
            lines.append(
                "  benchmark command (as supplied, not checked): "
                + shlex.join(self.benchmark_command)
            )
        return [_printable(line) for line in lines]


def _printable(text: str) -> str:
    """Escape control and format characters a bundle could use to forge output."""
    if text.isprintable():
        return text
    return "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode()
        for char in text
    )


def bundle_id_of(manifest: bytes) -> str:
    return "sha256:" + hashlib.sha256(manifest).hexdigest()


def manifest_bytes(files: Mapping[str, bytes]) -> bytes:
    """The canonical ``manifest.json`` for every file except itself."""
    entries = [
        {
            "path": path,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }
        for path, data in sorted(files.items())
        if path != MANIFEST_PATH
    ]
    document = {
        "files": entries,
        "kind": BUNDLE_MANIFEST_KIND,
        "schema_version": BUNDLE_SCHEMA_VERSION,
    }
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()


def export_result_bundle(
    *,
    imported: str | Path,
    source: str | Path,
    output: str | Path,
    records: str | Path | None = None,
    environment: str | Path | None = None,
    benchmark_command: Sequence[str] | None = None,
) -> BundleResult:
    """Write a bundle for the run ``imported`` was imported from.

    ``source`` and ``records`` are the files passed to ``import`` (for an
    ``aiperf --records`` import, ``source`` is the summary). They must be the
    files ``imported`` names, byte for byte, and importing them again must
    give ``imported``. ``environment`` is a manifest from
    ``llmtracefx-optimizer manifest`` on the benchmark host; without it this
    machine's manifest is collected and labelled as such.
    ``benchmark_command`` is recorded as supplied, with credential values
    redacted, and is not checked. ``output`` must not exist; a name ending
    in ``.tar.gz`` or ``.tgz`` writes a tarball, anything else a directory.
    """
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise BundleError(f"{output} already exists; a bundle is never overwritten")
    artifact_raw = _read_file(imported, MAX_IMPORTED_ARTIFACT_BYTES)
    artifact, artifact_data = _parse_imported(artifact_raw, str(imported))
    entries = _input_entries(artifact)
    given = [Path(source)] if records is None else [Path(source), Path(records)]
    if len(given) != len(entries):
        if artifact.source.tool == AIPERF_RECORDS_TOOL:
            raise BundleError(
                f"{imported} was imported from AIPerf per-request records; pass "
                "the summary as --source and the records file as --records"
            )
        raise BundleError(
            f"{imported} is a {artifact.source.tool} import of one file; "
            "--records applies only to `import aiperf --records` artifacts"
        )
    inputs: dict[str, bytes] = {}
    for path, (role, name, sha256) in zip(given, entries, strict=True):
        if path.name != name:
            raise BundleError(
                f"{imported} was imported from {name} as the {role}, not "
                f"{path.name}"
            )
        data = _read_file(path, MAX_EVIDENCE_ARTIFACT_BYTES)
        if hashlib.sha256(data).hexdigest() != sha256:
            raise BundleError(
                f"{path} is not the file {imported} was imported from: its "
                f"sha256 is {hashlib.sha256(data).hexdigest()[:12]}, the "
                f"artifact records {sha256[:12]}"
            )
        inputs[name] = data
    local_version = importer_version()
    difference = _reimport_difference(artifact, artifact_data, inputs)
    if difference is not None:
        hint = ""
        if artifact.importer_version != local_version:
            hint = (
                f"; {imported} was written by llmtracefx "
                f"{artifact.importer_version or '(source tree)'}, so import the "
                "source again with this version or export with that one"
            )
        raise BundleError(
            f"{imported} is not what llmtracefx "
            f"{local_version or '(source tree)'} imports from the source: first "
            f"difference at {difference}{hint}"
        )
    if environment is None:
        manifest = collect_environment_manifest()
        environment_raw = (manifest.to_json() + "\n").encode()
        origin = ENVIRONMENT_EXPORT_HOST
    else:
        environment_raw = _read_file(environment, MAX_METADATA_ARTIFACT_BYTES)
        manifest = _parse_environment(environment_raw, str(environment))
        origin = ENVIRONMENT_SUPPLIED
    command = _benchmark_command(benchmark_command)
    descriptor = _descriptor(
        artifact,
        exporter_version=local_version,
        environment_origin=origin,
        benchmark_command=command,
    )
    files = {
        DESCRIPTOR_PATH: _json_bytes(descriptor),
        IMPORTED_PATH: artifact_raw,
        ENVIRONMENT_PATH: environment_raw,
        **{f"{INPUTS_DIR}/{name}": data for name, data in inputs.items()},
    }
    for member in (DESCRIPTOR_PATH, ENVIRONMENT_PATH):
        if len(files[member]) > MAX_METADATA_ARTIFACT_BYTES:
            raise BundleError(
                f"{member} would exceed the {MAX_METADATA_ARTIFACT_BYTES}-byte limit"
            )
    files[MANIFEST_PATH] = manifest_bytes(files)
    try:
        if _is_tarball(output):
            atomic_write_bytes(output, _tarball(files))
        else:
            _write_directory(output, files)
    except OSError as exc:
        raise OSError(f"could not write {output}: {exc}") from exc
    return BundleResult(
        bundle_id=bundle_id_of(files[MANIFEST_PATH]),
        file_count=len(files),
        artifact=artifact,
        environment=manifest,
        environment_origin=origin,
        benchmark_command=command,
        exporter_version=local_version,
        checked_with=local_version,
    )


def verify_result_bundle(
    path: str | Path, *, expect: str | None = None
) -> BundleResult:
    """Re-check a bundle offline; raise :class:`BundleError` on any mismatch."""
    path = Path(path)
    files = _load_bundle(path)
    manifest_raw = files.get(MANIFEST_PATH)
    if manifest_raw is None:
        raise BundleError(f"{path} has no {MANIFEST_PATH}")
    bundle_id = bundle_id_of(manifest_raw)
    if expect is not None and bundle_id != expect:
        raise BundleError(f"{path} is bundle {bundle_id}, not the expected {expect}")
    listed = _parse_manifest(manifest_raw)
    for name in sorted(set(files) - set(listed) - {MANIFEST_PATH}):
        raise BundleError(f"{name} is in the bundle but not in {MANIFEST_PATH}")
    for name, (size, sha256) in listed.items():
        data = files.get(name)
        if data is None:
            raise BundleError(f"{name} is listed in {MANIFEST_PATH} but missing")
        if len(data) != size:
            raise BundleError(
                f"{name} is {len(data)} bytes; {MANIFEST_PATH} lists {size}"
            )
        if hashlib.sha256(data).hexdigest() != sha256:
            raise BundleError(f"{name} does not match its sha256 in {MANIFEST_PATH}")
    if manifest_bytes(files) != manifest_raw:
        raise BundleError(
            f"{MANIFEST_PATH} is not in canonical form, so its hash is not a "
            "stable bundle identity"
        )
    for required in (DESCRIPTOR_PATH, IMPORTED_PATH, ENVIRONMENT_PATH):
        if required not in files:
            raise BundleError(f"the bundle has no {required}")
    artifact, artifact_data = _parse_imported(files[IMPORTED_PATH], IMPORTED_PATH)
    entries = _input_entries(artifact)
    expected = {f"{INPUTS_DIR}/{name}" for _, name, _ in entries}
    for name in sorted(set(files) - expected - {*_METADATA_PATHS, IMPORTED_PATH}):
        raise BundleError(f"{name} is not a file {IMPORTED_PATH} was imported from")
    inputs: dict[str, bytes] = {}
    for role, name, sha256 in entries:
        data = files.get(f"{INPUTS_DIR}/{name}")
        if data is None:
            raise BundleError(
                f"the bundle has no {INPUTS_DIR}/{name}, the {role} "
                f"{IMPORTED_PATH} was imported from"
            )
        if hashlib.sha256(data).hexdigest() != sha256:
            raise BundleError(
                f"{INPUTS_DIR}/{name} is not the {role} {IMPORTED_PATH} was "
                f"imported from: its sha256 differs from {sha256[:12]}"
            )
        inputs[name] = data
    environment = _parse_environment(files[ENVIRONMENT_PATH], ENVIRONMENT_PATH)
    exporter_version, origin, command = _check_descriptor(
        files[DESCRIPTOR_PATH], artifact
    )
    local_version = importer_version()
    difference = _reimport_difference(artifact, artifact_data, inputs)
    if difference is not None:
        message = (
            f"{IMPORTED_PATH} is not what llmtracefx "
            f"{local_version or '(source tree)'} imports from the bundled "
            f"source: first difference at {difference}"
        )
        if exporter_version is not None and exporter_version != local_version:
            message += (
                f". The bundle was exported with llmtracefx {exporter_version}; "
                "check it with that version: uvx --from "
                f"{shlex.quote(f'llmtracefx=={exporter_version}')} "
                f"llmtracefx-optimizer verify bundle {shlex.quote(str(path))}"
            )
        raise BundleError(message)
    return BundleResult(
        bundle_id=bundle_id,
        file_count=len(files),
        artifact=artifact,
        environment=environment,
        environment_origin=origin,
        benchmark_command=command,
        exporter_version=exporter_version,
        checked_with=local_version,
    )


def _read_file(path: str | Path, limit: int) -> bytes:
    try:
        return read_bounded_regular_bytes(path, limit)
    except (OSError, ArtifactReadError) as exc:
        raise BundleError(f"{path}: {exc}") from exc


def _json_bytes(data: Any) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def _decode(raw: bytes, label: str) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BundleError(f"{label} is not UTF-8 text: {exc}") from exc
    try:
        return parse_json_document(text, label, reject_duplicate_keys=True)
    except BenchmarkImportError as exc:
        raise BundleError(str(exc)) from exc


def _parse_imported(raw: bytes, label: str) -> tuple[ImportedBenchmark, Any]:
    data = _decode(raw, label)
    try:
        artifact = ImportedBenchmark.from_dict(data)
    except ImportedArtifactError as exc:
        raise BundleError(f"{label}: {exc}") from exc
    if artifact.source.tool not in BUNDLE_TOOLS:
        raise BundleError(
            f"{label} is a {artifact.source.tool} import; bundles cover "
            "`import vllm-bench` and `import aiperf` (with or without --records)"
        )
    return artifact, data


def _input_entries(artifact: ImportedBenchmark) -> list[tuple[str, str, str]]:
    """``(role, file name, sha256)`` of each file, in ``import`` argument order."""
    source = artifact.source
    if source.tool == AIPERF_RECORDS_TOOL:
        assert source.companion_filename is not None
        assert source.companion_sha256 is not None
        entries = [
            ("summary", source.companion_filename, source.companion_sha256),
            ("records", source.filename, source.sha256),
        ]
    else:
        entries = [("source", source.filename, source.sha256)]
    for _, name, _ in entries:
        if not _SEGMENT.fullmatch(name):
            raise BundleError(
                f"the source file name {name!r} cannot be bundled; rename it to "
                "letters, digits, '.', '_', '+' and '-' (at most 100, starting "
                "with a letter or digit) and import it again"
            )
    if len({name.lower() for _, name, _ in entries}) != len(entries):
        raise BundleError(
            "the summary and records files need names that differ in more than "
            "letter case; rename one and import again"
        )
    return entries


def _import_command(artifact: ImportedBenchmark) -> list[str]:
    entries = _input_entries(artifact)
    argv = [
        "llmtracefx-optimizer",
        "import",
        _IMPORT_COMMANDS[artifact.source.tool],
        f"{INPUTS_DIR}/{entries[0][1]}",
    ]
    if artifact.source.tool == AIPERF_RECORDS_TOOL:
        argv += ["--records", f"{INPUTS_DIR}/{entries[1][1]}"]
        for name in SLO_TARGETS:
            if name in artifact.slo:
                flag = f"--slo-{name.removesuffix('_ms')}-ms"
                argv += [flag, repr(float(artifact.slo[name]))]
    return argv


def _descriptor(
    artifact: ImportedBenchmark,
    *,
    exporter_version: str | None,
    environment_origin: str,
    benchmark_command: Sequence[str] | None,
) -> dict[str, Any]:
    return {
        "kind": BUNDLE_KIND,
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "exporter": {"name": "llmtracefx", "version": exporter_version},
        "imported": {
            "path": IMPORTED_PATH,
            "tool": artifact.source.tool,
            "importer_version": artifact.importer_version,
        },
        "inputs": [
            {"role": role, "path": f"{INPUTS_DIR}/{name}", "sha256": sha256}
            for role, name, sha256 in _input_entries(artifact)
        ],
        "import_command": _import_command(artifact),
        "environment": {"path": ENVIRONMENT_PATH, "origin": environment_origin},
        "benchmark_command": (
            None
            if benchmark_command is None
            else {
                "argv": list(benchmark_command),
                "provenance": USER_SUPPLIED,
                "checked": False,
            }
        ),
    }


def _check_descriptor(
    raw: bytes, artifact: ImportedBenchmark
) -> tuple[str | None, str, tuple[str, ...] | None]:
    data = _decode(raw, DESCRIPTOR_PATH)
    if not isinstance(data, dict) or data.get("kind") != BUNDLE_KIND:
        raise BundleError(f"{DESCRIPTOR_PATH} is not a {BUNDLE_KIND} descriptor")
    if data.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise BundleError(
            f"{DESCRIPTOR_PATH} schema_version {data.get('schema_version')!r} is "
            f"not supported (this version reads {BUNDLE_SCHEMA_VERSION!r})"
        )
    exporter = data.get("exporter")
    version = exporter.get("version") if isinstance(exporter, dict) else None
    if version is not None and (
        not isinstance(version, str) or not _VERSION.fullmatch(version)
    ):
        raise BundleError(
            f"{DESCRIPTOR_PATH} exporter.version {str(version)[:40]!r} is not a "
            "version number"
        )
    environment = data.get("environment")
    origin = environment.get("origin") if isinstance(environment, dict) else None
    if origin not in (ENVIRONMENT_SUPPLIED, ENVIRONMENT_EXPORT_HOST):
        raise BundleError(
            f"{DESCRIPTOR_PATH} environment.origin must be "
            f"{ENVIRONMENT_SUPPLIED!r} or {ENVIRONMENT_EXPORT_HOST!r}"
        )
    command: tuple[str, ...] | None = None
    recorded = data.get("benchmark_command")
    if recorded is not None:
        argv = recorded.get("argv") if isinstance(recorded, dict) else None
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(item, str) for item in argv)
        ):
            raise BundleError(
                f"{DESCRIPTOR_PATH} benchmark_command.argv must be a non-empty "
                "list of strings"
            )
        command = tuple(argv)
    expected = _descriptor(
        artifact,
        exporter_version=version,
        environment_origin=origin,
        benchmark_command=command,
    )
    difference = _first_difference(expected, data)
    if difference is not None:
        raise BundleError(
            f"{DESCRIPTOR_PATH} does not describe {IMPORTED_PATH}: first "
            f"difference at {difference}"
        )
    return version, origin, command


def _benchmark_command(argv: Sequence[str] | None) -> tuple[str, ...] | None:
    if not argv:
        return None
    command = redact_argv(list(argv))
    if len(json.dumps(command).encode()) > _MAX_COMMAND_BYTES:
        raise BundleError(
            f"the benchmark command is longer than {_MAX_COMMAND_BYTES} bytes"
        )
    return command


def _parse_environment(raw: bytes, label: str) -> EnvironmentManifest:
    data = _decode(raw, label)
    hint = "write one with `llmtracefx-optimizer manifest` on the benchmark host"
    if not isinstance(data, dict):
        raise BundleError(f"{label} is not an environment manifest; {hint}")
    for name in _ENVIRONMENT_FIELDS:
        if not isinstance(data.get(name), str):
            raise BundleError(
                f"{label} is not an environment manifest: {name} must be a "
                f"string; {hint}"
            )
    try:
        return EnvironmentManifest.from_dict(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise BundleError(f"{label} is not an environment manifest: {exc}") from exc


def _reimport_difference(
    artifact: ImportedBenchmark, data: Any, inputs: Mapping[str, bytes]
) -> str | None:
    """Import the inputs again; the first key path where it differs from ``data``.

    The importer version is the one field allowed to differ: an artifact an
    older LLMTraceFX wrote still verifies when this one maps the file the
    same way.
    """
    source = artifact.source
    with tempfile.TemporaryDirectory(prefix="llmtracefx-bundle-") as directory:
        root = Path(directory)
        for name, content in inputs.items():
            (root / name).write_bytes(content)
        try:
            if source.tool == AIPERF_RECORDS_TOOL:
                assert source.companion_filename is not None
                again = import_aiperf_records_file(
                    root / source.companion_filename,
                    root / source.filename,
                    slo=dict(artifact.slo),
                )
            else:
                again = import_benchmark_file(root / source.filename, source.tool)
        except BenchmarkImportError as exc:
            message = str(exc).replace(f"{root}{os.sep}", f"{INPUTS_DIR}/")
            raise BundleError(f"importing the source again failed: {message}") from exc
    return _first_difference(
        _without_importer_version(json.loads(again.to_json())),
        _without_importer_version(data),
    )


def _without_importer_version(data: Any) -> Any:
    if not isinstance(data, dict) or not isinstance(data.get("importer"), dict):
        return data
    importer = {k: v for k, v in data["importer"].items() if k != "version"}
    return {**data, "importer": importer}


def _first_difference(expected: Any, actual: Any, path: str = "") -> str | None:
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in [*expected, *(k for k in actual if k not in expected)]:
            where = f"{path}.{key}" if path else str(key)
            if key not in expected or key not in actual:
                return where
            found = _first_difference(expected[key], actual[key], where)
            if found is not None:
                return found
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return path or "(top level)"
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            found = _first_difference(left, right, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    if type(expected) is not type(actual) or expected != actual:
        return path or "(top level)"
    return None


def _parse_manifest(raw: bytes) -> dict[str, tuple[int, str]]:
    data = _decode(raw, MANIFEST_PATH)
    if not isinstance(data, dict) or data.get("kind") != BUNDLE_MANIFEST_KIND:
        raise BundleError(f"{MANIFEST_PATH} is not a {BUNDLE_MANIFEST_KIND}")
    if data.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise BundleError(
            f"{MANIFEST_PATH} schema_version {data.get('schema_version')!r} is "
            f"not supported (this version reads {BUNDLE_SCHEMA_VERSION!r})"
        )
    entries = data.get("files")
    if not isinstance(entries, list):
        raise BundleError(f"{MANIFEST_PATH} files must be a list")
    listed: dict[str, tuple[int, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
            "path",
            "sha256",
            "size_bytes",
        }:
            raise BundleError(
                f"{MANIFEST_PATH} entries need exactly path, sha256 and size_bytes"
            )
        name, sha256, size = entry["path"], entry["sha256"], entry["size_bytes"]
        if not isinstance(name, str) or name == MANIFEST_PATH:
            raise BundleError(f"{MANIFEST_PATH} lists a bad path {name!r}")
        _member_limit(name)
        if name in listed:
            raise BundleError(f"{MANIFEST_PATH} lists {name} twice")
        if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
            raise BundleError(f"{MANIFEST_PATH} sha256 of {name} is not lowercase hex")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise BundleError(f"{MANIFEST_PATH} size_bytes of {name} is not a count")
        listed[name] = (size, sha256)
    return listed


def _member_limit(name: str) -> int:
    """The byte limit for a bundle path; refuse a path a bundle never holds."""
    if name in _METADATA_PATHS:
        return MAX_METADATA_ARTIFACT_BYTES
    if name == IMPORTED_PATH:
        return MAX_IMPORTED_ARTIFACT_BYTES
    directory, _, base = name.partition("/")
    if directory == INPUTS_DIR and _SEGMENT.fullmatch(base):
        return MAX_EVIDENCE_ARTIFACT_BYTES
    raise BundleError(f"{name[:120]!r} is not a file a result bundle holds")


def _load_bundle(path: Path) -> dict[str, bytes]:
    if path.is_symlink():
        raise BundleError(f"{path} is a symlink; pass the bundle itself")
    if path.is_dir():
        return _load_directory(path)
    if not path.exists():
        raise BundleError(f"{path} does not exist")
    raw = _read_file(path, _MAX_BUNDLE_BYTES)
    return _load_tarball(_gunzip(raw, str(path)), str(path))


def _add(files: dict[str, bytes], name: str, data: bytes) -> None:
    if len(files) >= _MAX_FILES:
        raise BundleError(f"the bundle holds more than {_MAX_FILES} files")
    if name in files:
        raise BundleError(f"the bundle holds {name} twice")
    files[name] = data
    if sum(len(item) for item in files.values()) > _MAX_BUNDLE_BYTES:
        raise BundleError(f"the bundle is larger than {_MAX_BUNDLE_BYTES} bytes")


def _load_directory(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    pending = [(root, "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as scan:
            entries = sorted(scan, key=lambda entry: entry.name)
        for entry in entries:
            name = prefix + entry.name
            if entry.is_symlink():
                raise BundleError(f"{name} is a symlink; a bundle holds regular files")
            if entry.is_dir(follow_symlinks=False):
                if prefix or entry.name != INPUTS_DIR:
                    raise BundleError(f"{name}/ is not a directory a bundle holds")
                pending.append((Path(entry.path), f"{INPUTS_DIR}/"))
                continue
            if not entry.is_file(follow_symlinks=False):
                raise BundleError(f"{name} is not a regular file")
            _add(files, name, _read_file(entry.path, _member_limit(name)))
    return files


def _gunzip(raw: bytes, label: str) -> bytes:
    decompressor = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    try:
        data = decompressor.decompress(raw, _MAX_BUNDLE_BYTES + 1)
    except zlib.error as exc:
        raise BundleError(
            f"{label} is neither a bundle directory nor a .tar.gz: {exc}"
        ) from exc
    if len(data) > _MAX_BUNDLE_BYTES or decompressor.unconsumed_tail:
        raise BundleError(f"{label} unpacks to more than {_MAX_BUNDLE_BYTES} bytes")
    if not decompressor.eof:
        raise BundleError(f"{label} is truncated")
    if decompressor.unused_data:
        raise BundleError(f"{label} has data after its gzip stream")
    return data


def _load_tarball(data: bytes, label: str) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
            for member in archive:
                if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
                    raise BundleError(
                        f"{member.name[:120]!r} in {label} is not a regular file"
                    )
                limit = _member_limit(member.name)
                if member.size > limit:
                    raise BundleError(
                        f"{member.name} exceeds the {limit}-byte size limit"
                    )
                extracted = archive.extractfile(member)
                assert extracted is not None
                _add(files, member.name, extracted.read())
    except (tarfile.TarError, EOFError, UnicodeError) as exc:
        raise BundleError(f"{label} is not a readable tar archive: {exc}") from exc
    # tarfile stops quietly at a bad header, where tar tools skip it and unpack
    # what follows, so only the exact stream export writes is accepted.
    if _tar_bytes(files) != data:
        raise BundleError(
            f"{label} is not the tarball export bundle writes for its files "
            "(other headers, order or data after the last file), so a tar tool "
            "could unpack files this check did not see"
        )
    return files


def _is_tarball(path: Path) -> bool:
    return path.name.endswith((".tar.gz", ".tgz"))


def _tar_bytes(files: Mapping[str, bytes]) -> bytes:
    """A tar stream that depends only on the files: sorted, no times or owners."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size = len(files[name])
            info.mtime = 0
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(files[name]))
    return buffer.getvalue()


def _tarball(files: Mapping[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=buffer, compresslevel=9, mtime=0
    ) as compressed:
        compressed.write(_tar_bytes(files))
    return buffer.getvalue()


def _write_directory(output: Path, files: Mapping[str, bytes]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.tmp-{secrets.token_hex(8)}"
    staging.mkdir()
    try:
        for name, data in files.items():
            target = staging / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
        if output.exists() or output.is_symlink():
            raise OSError(f"{output} appeared while the bundle was written")
        os.rename(staging, output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _bundle_id_argument(value: str) -> str:
    if not _BUNDLE_ID.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "must be sha256: followed by 64 lowercase hex digits"
        )
    return value


def _cmd_export_bundle(args: argparse.Namespace) -> int:
    command = list(args.benchmark_command or [])
    if command and command[0] == "--":
        command = command[1:]
    try:
        result = export_result_bundle(
            imported=args.imported,
            source=args.source,
            records=args.records,
            output=args.output,
            environment=args.environment,
            benchmark_command=command,
        )
    except BundleError as exc:
        print(f"export bundle: {_printable(str(exc))}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"export bundle: {_printable(str(exc))}", file=sys.stderr)
        return 1
    print(f"bundle {result.bundle_id} ({result.file_count} files)")
    print("\n".join(result.summary_lines()))
    print(f"written to {args.output}")
    return 0


def _cmd_verify_bundle(args: argparse.Namespace) -> int:
    try:
        result = verify_result_bundle(args.bundle, expect=args.expect)
    except BundleError as exc:
        print(f"verify bundle: refused: {_printable(str(exc))}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"verify bundle: refused: {_printable(str(exc))}", file=sys.stderr)
        return 2
    print(f"verified bundle {result.bundle_id} ({result.file_count} files)")
    print("\n".join(result.summary_lines()))
    return 0


def add_export_bundle_parser(export_subparsers: Any) -> None:
    """Register ``export bundle`` on the ``export`` subcommands."""
    parser: argparse.ArgumentParser = export_subparsers.add_parser(
        "bundle",
        help=(
            "Pack an imported vllm-bench or aiperf run with its source file, an "
            "environment manifest and the benchmark command into a hash-bound "
            "result bundle that `verify bundle` re-checks offline. Exit 0 "
            "written, 2 refused, 1 write error."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--imported",
        required=True,
        help="Artifact written by `import vllm-bench` or `import aiperf`",
    )
    parser.add_argument(
        "--source",
        required=True,
        help=(
            "The file that was imported (the AIPerf summary for a --records "
            "import), byte for byte"
        ),
    )
    parser.add_argument(
        "--records",
        default=None,
        metavar="PROFILE_EXPORT_JSONL",
        help="The --records file of an `import aiperf --records` artifact",
    )
    parser.add_argument(
        "--environment",
        default=None,
        metavar="MANIFEST_JSON",
        help=(
            "Environment manifest from `llmtracefx-optimizer manifest` on the "
            "benchmark host (default: collect one on this machine, labelled "
            "as the exporting machine; it records when it was collected, so "
            "each export then gets a new bundle id)"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        help=(
            "New directory, or a file ending in .tar.gz or .tgz for a "
            "deterministic tarball; never overwritten"
        ),
    )
    parser.add_argument(
        "benchmark_command",
        nargs=argparse.REMAINDER,
        help=(
            "-- followed by the benchmark command, recorded as supplied with "
            "credential values redacted; not checked"
        ),
    )
    parser.set_defaults(func=_cmd_export_bundle)


def add_verify_parser(subparsers: Any) -> None:
    """Register ``verify`` and its ``bundle`` subcommand on the main CLI."""
    verify: argparse.ArgumentParser = subparsers.add_parser(
        "verify",
        help="Re-check a result bundle offline, refusing on any mismatch",
        allow_abbrev=False,
    )
    commands = verify.add_subparsers(dest="verify_command", required=True)
    bundle = commands.add_parser(
        "bundle",
        help=(
            "Check every file against manifest.json, import the bundled source "
            "again and refuse unless it gives the bundled artifact. Exit 0 "
            "verified, 2 refused."
        ),
        allow_abbrev=False,
    )
    bundle.add_argument("bundle", help="Bundle directory or .tar.gz")
    bundle.add_argument(
        "--expect",
        type=_bundle_id_argument,
        default=None,
        metavar="SHA256:HEX",
        help="Refuse unless the bundle identity (sha256 of manifest.json) is this",
    )
    bundle.set_defaults(func=_cmd_verify_bundle)
