"""Provider-neutral host orchestration for ``qwen3-8b-vllm-kv-truth-v1``.

This module is the one place that is allowed to build a real, executable
``ssh``/``scp``/``docker`` argv for the CloudRift vLLM KV-cache truth audit
plan's remote protocol -- and the one place that enforces every hard
execution gate before it may run. It never itself opens a socket, imports
``vllm``/``torch``, or reads a private key's *contents*; every stage method
builds argv and hands it to an injectable :class:`CommandRunner`, so this
module's own tests drive the complete stage/state machine with a hermetic
fake and never perform SSH, network, provider, model, image, or GPU I/O.

Design constraints this module exists to satisfy (see the approved plan and
the delegated task's hard requirements):

1. **No individual host/user/key/known-hosts/remote-path CLI args.** The
   orchestrator is constructed from a single :class:`ProtectedExecutionConfig`
   loaded from one protected file path, plus a single
   :class:`RunAuthorization` loaded from one explicit authorization JSON
   path. Sensitive fields are ``repr=False`` and are never written to any
   evidence artifact, receipt, or log line this module produces --
   :meth:`StrictSSHOptions.public_record` is the only representation that
   ever feeds anything persisted.
2. **A signed, self-sealed run authorization** binds the protocol ID, the
   exact repository HEAD for the *future* merged commit (never the current
   feature commit -- this module has no code path that reads or defaults to
   ``git rev-parse HEAD``), the base image digest, the expected derived
   image source digest, the exact model/revision/inventory digest, GPU
   expectations, rate/cap, billing/boot timestamp, the derived operational
   cutoff and cleanup reserve, authorization time/expiry, zero
   retries/replacements, and a nonce -- see :class:`RunAuthorization`. No
   absolute timestamp from the plan's already-terminated VM is hardcoded
   anywhere in this module; every cutoff is computed from the
   caller-supplied boot time, rate, cap, and explicit operational cutoff.
3. Checked source and the digest-pinned image are staged before acquisition.
   The image must attest the exact ``huggingface_hub.snapshot_download``
   package/version/interface/source; only then may one labeled, explicitly
   networked, non-GPU container acquire the model. The vanilla host never
   needs a Hugging Face CLI or Python package.
4. Model acquisition is verified file-by-file on the host against the
   already-committed 15-file/16,397,461,266-byte SHA-256 inventory
   (``qwen3-8b-conversion-manifest-v1.json``), not just a count/byte total.
5. Every GPU-lane container runs with ``--network none``, the fixed offline
   environment, and a run-scoped Docker label so teardown can find and stop
   *only* this run's containers -- never every container on the host.
6. Once lifecycle execution begins, teardown runs in a fixed order,
   transferring and locally verifying evidence *before* any remote deletion,
   and never issues an unscoped ``rm -rf`` or ``docker rm``/``docker stop``
   against unvalidated input.

The in-container runner generates its own identity receipt and runtime
attestation from installed package/source/model/GPU state. This host module
supplies only independently verified expectations (checked source HEAD,
inspected derived image ID, immutable model identity, and GPU pins); caller
strings alone never establish runtime support.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import ipaddress
import json
import os
import re
import shlex
import signal
import stat
import subprocess
import tarfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any, NoReturn, Protocol

from llmtracefx.cache_audit.adapters.vllm import (
    REQUIRED_VLLM_COMMIT,
    REQUIRED_VLLM_VERSION,
)
from llmtracefx.deploy.errors import DeploymentPlanError
from llmtracefx.optimizer._artifact_io import (
    ArtifactReadError,
    read_bounded_regular_bytes,
    read_bounded_regular_text,
    reject_non_finite_json_constant,
)
from llmtracefx.vllm_kv_truth.runner import (
    BASE_IMAGE_REFERENCE,
    EXPECTED_DRIVER,
    EXPECTED_GPU_NAME,
    EXPECTED_MEMORY_MIB,
    EXPECTED_MODEL_BYTES,
    EXPECTED_MODEL_FILE_COUNT,
    MODEL_ID,
    MODEL_REVISION,
    PROTOCOL_ID,
    REQUIRED_ENVIRONMENT_VARIABLES,
    VLLM_SOURCE_COMMIT,
    KVTruthProtocolError,
    verify_protocol_receipt,
)

from . import evidence
from .model_download import (
    DOWNLOADER_INTERFACE,
    DOWNLOADER_PACKAGE,
    DOWNLOADER_SOURCE,
    DOWNLOADER_VERSION,
)

MAX_CONFIG_ARTIFACT_BYTES = 64 * 1024
MAX_AUTHORIZATION_ARTIFACT_BYTES = 64 * 1024
MAX_TOFU_ARTIFACT_BYTES = 64 * 1024
MAX_MANIFEST_ARTIFACT_BYTES = 4 * 1024 * 1024
MAX_SOURCE_ARCHIVE_BYTES = 256 * 1024 * 1024

_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_SHA256_REF = re.compile(r"^sha256:[0-9a-f]{64}$")
_COMMIT_HEX = re.compile(r"^[0-9a-f]{40}$")
_NONCE_HEX = re.compile(r"^[0-9a-f]{32,64}$")
_SAFE_REMOTE_PATH = re.compile(r"^/[A-Za-z0-9._/-]{0,4096}$")
_SAFE_OPENSSH_LOCAL_PATH = re.compile(r"^/[A-Za-z0-9._/-]{1,4095}$")
_SAFE_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_HOSTNAME_OR_IP = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.:-]{0,253}[A-Za-z0-9])?$")
_SAFE_USER = re.compile(r"^[A-Za-z_][A-Za-z0-9._-]{0,31}$")
_OPENSSH_SHA256_FINGERPRINT = re.compile(r"^SHA256:[A-Za-z0-9+/]{43}$")

EXPECTED_GPU_COMPUTE_CAPABILITY = "8.9"
MINIMUM_HOST_RAM_BYTES = 48_000_000_000
MINIMUM_DISK_FREE_BYTES = 250_000_000_000

MODEL_CONVERSION_MANIFEST_PATH = (
    Path(__file__).resolve().parents[1]
    / "optimizer"
    / "lab"
    / "qwen3_8b"
    / "data"
    / "qwen3-8b-conversion-manifest-v1.json"
)


class HostOrchestrationError(DeploymentPlanError):
    """Raised whenever a config/authorization/stage invariant is violated."""

    def __init__(
        self,
        message: str,
        *,
        stage: str | None = None,
        substage: str | None = None,
        reason_code: str | None = None,
        signal_number: int | None = None,
    ) -> None:
        self.stage = stage
        self.substage = substage
        self.reason_code = reason_code
        self.signal_number = signal_number
        if stage is not None and substage is not None and reason_code is not None:
            message = f"{stage}/{substage}: {reason_code}: {message}"
        super().__init__(message)


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def _parse_utc(value: Any, *, field_name: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise HostOrchestrationError(f"{field_name} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HostOrchestrationError(
            f"{field_name} must be an ISO-8601 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise HostOrchestrationError(f"{field_name} must include a UTC offset")
    return parsed.astimezone(UTC)


def _canonical_timestamp(value: datetime) -> str:
    return (
        value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    )


def _canonical_decimal(value: Any, *, field_name: str, minimum: str = "0") -> Decimal:
    if not isinstance(value, str) or not value:
        raise HostOrchestrationError(f"{field_name} must be a decimal string")
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise HostOrchestrationError(f"{field_name} is not a valid decimal") from exc
    if not parsed.is_finite() or parsed <= Decimal(minimum):
        raise HostOrchestrationError(f"{field_name} must be a finite positive decimal")
    quantized = parsed.quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN)
    if str(parsed) != _money_str(quantized) and parsed != quantized:
        raise HostOrchestrationError(f"{field_name} must already be canonical")
    return quantized


def _money_str(value: Decimal) -> str:
    return format(value.quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN), "f")


def _require_safe_regular_file(path: Path, *, label: str) -> Path:
    """Reject a symlink or non-regular file without following it.

    Uses ``os.lstat`` (never ``stat``/``os.stat``) so a symlink is detected
    *before* any attempt to resolve or open it, closing the classic
    TOCTOU/symlink-substitution gap a naive ``path.is_file()`` check leaves
    open.
    """

    try:
        info = path.lstat()
    except OSError as exc:
        raise HostOrchestrationError(f"{label} could not be inspected: {exc}") from exc
    if stat.S_ISLNK(info.st_mode):
        raise HostOrchestrationError(f"{label} must not be a symlink")
    if not stat.S_ISREG(info.st_mode):
        raise HostOrchestrationError(f"{label} must be a regular file")
    return path


def _require_unambiguous_absolute_local_path(value: str | Path, *, label: str) -> Path:
    raw = os.fspath(value)
    path = Path(raw)
    if (
        not path.is_absolute()
        or ".." in path.parts
        or "//" in raw
        or str(path) != raw
        or any(ord(character) < 32 for character in raw)
    ):
        raise HostOrchestrationError(f"{label} must be an unambiguous absolute path")
    return path


def _require_literal_openssh_path(value: str, *, label: str) -> Path:
    path = _require_unambiguous_absolute_local_path(value, label=label)
    if _SAFE_OPENSSH_LOCAL_PATH.fullmatch(value) is None:
        raise HostOrchestrationError(
            f"{label} contains characters interpreted by OpenSSH"
        )
    return path


def _require_canonical_ip_literal(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise HostOrchestrationError(f"{field_name} must be an IP literal")
    try:
        parsed = ipaddress.ip_address(value)
    except ValueError as exc:
        raise HostOrchestrationError(
            f"{field_name} must be an IP literal; DNS names are not allowed"
        ) from exc
    canonical = str(parsed)
    if value != canonical:
        raise HostOrchestrationError(
            f"{field_name} must use the canonical IP literal spelling"
        )
    return canonical


def _require_private_parent(path: Path, *, label: str) -> None:
    _require_trusted_ancestry(path, label=label)
    parent = path.parent
    try:
        info = parent.lstat()
    except OSError as exc:
        raise HostOrchestrationError(
            f"{label} parent directory could not be inspected: {exc}"
        ) from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise HostOrchestrationError(f"{label} parent must be a non-symlink directory")
    if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise HostOrchestrationError(
            f"{label} parent must be current-user-owned with mode 0700"
        )


def _require_trusted_ancestry(path: Path, *, label: str) -> None:
    cursor = Path("/")
    for component in path.parent.parts[1:]:
        cursor /= component
        try:
            info = cursor.lstat()
        except OSError as exc:
            raise HostOrchestrationError(
                f"{label} ancestor could not be inspected: {exc}"
            ) from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise HostOrchestrationError(
                f"{label} ancestry must contain only non-symlink directories"
            )
        if info.st_uid not in {0, os.geteuid()}:
            raise HostOrchestrationError(
                f"{label} ancestry contains an untrusted owner"
            )
        if stat.S_IMODE(info.st_mode) & 0o022:
            root_owned_sticky = info.st_uid == 0 and bool(info.st_mode & stat.S_ISVTX)
            if not root_owned_sticky:
                raise HostOrchestrationError(
                    f"{label} ancestry contains a group- or world-writable directory"
                )


def _decode_ed25519_public_key(key_base64: Any) -> bytes:
    if not isinstance(key_base64, str) or not key_base64:
        raise HostOrchestrationError("ED25519 public key must be non-empty base64")
    try:
        decoded = base64.b64decode(key_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HostOrchestrationError(
            "ED25519 public key is not valid canonical base64"
        ) from exc
    if base64.b64encode(decoded).decode("ascii") != key_base64:
        raise HostOrchestrationError("ED25519 public key is not valid canonical base64")
    if len(decoded) < 4:
        raise HostOrchestrationError("ED25519 public key is truncated")
    algorithm_length = int.from_bytes(decoded[:4], "big")
    algorithm_end = 4 + algorithm_length
    if decoded[4:algorithm_end] != b"ssh-ed25519":
        raise HostOrchestrationError(
            "ED25519 public key blob does not identify ssh-ed25519"
        )
    if len(decoded) < algorithm_end + 4:
        raise HostOrchestrationError("ED25519 public key is truncated")
    key_length = int.from_bytes(decoded[algorithm_end : algorithm_end + 4], "big")
    key = decoded[algorithm_end + 4 :]
    if key_length != 32 or len(key) != 32:
        raise HostOrchestrationError(
            "ED25519 public key blob must contain exactly 32 key bytes"
        )
    return decoded


def openssh_sha256_fingerprint(key_blob: bytes) -> str:
    encoded = base64.b64encode(hashlib.sha256(key_blob).digest())
    return "SHA256:" + encoded.rstrip(b"=").decode("ascii")


def openssh_known_hosts_host_token(host: str, port: int) -> str:
    return host if port == 22 else f"[{host}]:{port}"


def _require_private_key_permissions(path: Path, *, label: str) -> Path:
    """Require exactly ``0600`` (owner read/write only, no group/other bits)."""

    _require_safe_regular_file(path, label=label)
    mode = stat.S_IMODE(path.lstat().st_mode)
    if mode != 0o600:
        raise HostOrchestrationError(
            f"{label} must be mode 0600 (owner read/write only); found {oct(mode)}"
        )
    return path


def _require_not_group_or_world_readable(path: Path, *, label: str) -> Path:
    """Require no group/other permission bits at all (``mode & 0o077 == 0``)."""

    _require_safe_regular_file(path, label=label)
    mode = stat.S_IMODE(path.lstat().st_mode)
    if mode & 0o077:
        raise HostOrchestrationError(
            f"{label} must not be group- or world-readable/writable; found {oct(mode)}"
        )
    return path


def _require_safe_remote_path(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or _SAFE_REMOTE_PATH.fullmatch(value) is None:
        raise HostOrchestrationError(
            f"{field_name} must be an absolute path of safe characters"
        )
    if any(part == ".." for part in value.split("/")):
        raise HostOrchestrationError(f"{field_name} must not contain '..'")
    return value


def _require_label(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or _SAFE_LABEL.fullmatch(value) is None:
        raise HostOrchestrationError(
            f"{field_name} must be a short label matching "
            "[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
        )
    return value


def _require_pattern(value: Any, pattern: re.Pattern[str], *, field_name: str) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise HostOrchestrationError(f"{field_name} does not match the required shape")
    return value


# ---------------------------------------------------------------------------
# Host-key trust enrollment and protected execution config.
# ---------------------------------------------------------------------------

PROVIDER_PINNED_CONFIG_SCHEMA_VERSION = "2"
TOFU_CONFIG_SCHEMA_VERSION = "3"
PROTECTED_CONFIG_SCHEMA_VERSION = PROVIDER_PINNED_CONFIG_SCHEMA_VERSION
TOFU_ENROLLMENT_REQUEST_SCHEMA_VERSION = "1"
TOFU_ENROLLMENT_RECEIPT_SCHEMA_VERSION = "1"
TOFU_UNVERIFIED_ACKNOWLEDGEMENT = (
    "I understand that provider identity was not independently authenticated "
    "and that TOFU enrollment does not resist an active MITM."
)
TOFU_IDENTITY_STATEMENT = (
    "Provider identity was not independently authenticated; this key was "
    "observed unauthenticated from the preregistered endpoint."
)
SSH_KEYSCAN_PATH = "/usr/bin/ssh-keyscan"
SSH_KEYSCAN_CONNECT_TIMEOUT_SECONDS = 5
SSH_KEYSCAN_PROCESS_TIMEOUT_SECONDS = 10
SSH_KEYSCAN_ENVIRONMENT = {
    "PATH": "/usr/bin:/bin:/usr/local/bin",
    "LANG": "C",
    "LC_ALL": "C",
}


class HostKeyTrustPolicy(str, Enum):  # noqa: UP042 - StrEnum changes str()
    PROVIDER_PINNED = "provider_pinned"
    TOFU_UNVERIFIED = "tofu_unverified"

    @classmethod
    def parse(cls, value: Any) -> HostKeyTrustPolicy:
        if not isinstance(value, str):
            raise HostOrchestrationError("host_key_trust_policy must be a string")
        try:
            return cls(value)
        except ValueError as exc:
            raise HostOrchestrationError(
                "host_key_trust_policy must be 'provider_pinned' or 'tofu_unverified'"
            ) from exc


@dataclass(frozen=True)
class TofuEnrollmentRequest:
    host: str = field(repr=False)
    port: int = field(repr=False)
    known_hosts_path: Path = field(repr=False)
    receipt_path: Path = field(repr=False)

    @classmethod
    def read(cls, path: Path) -> TofuEnrollmentRequest:
        _require_private_parent(path, label="TOFU enrollment request")
        _require_not_group_or_world_readable(path, label="TOFU enrollment request")
        try:
            raw = json.loads(
                read_bounded_regular_text(path, MAX_TOFU_ARTIFACT_BYTES),
                parse_constant=reject_non_finite_json_constant,
            )
        except (OSError, ArtifactReadError, ValueError, RecursionError) as exc:
            raise HostOrchestrationError(
                f"TOFU enrollment request could not be read safely: {exc}"
            ) from exc
        required = {
            "schema_version",
            "host_key_trust_policy",
            "tofu_unverified_acknowledgement",
            "host",
            "port",
            "known_hosts_path",
            "receipt_path",
        }
        if not isinstance(raw, dict) or set(raw) != required:
            raise HostOrchestrationError(
                "TOFU enrollment request keys differ from the required set"
            )
        if raw["schema_version"] != TOFU_ENROLLMENT_REQUEST_SCHEMA_VERSION:
            raise HostOrchestrationError(
                "TOFU enrollment request schema_version is unsupported"
            )
        if (
            HostKeyTrustPolicy.parse(raw["host_key_trust_policy"])
            is not HostKeyTrustPolicy.TOFU_UNVERIFIED
        ):
            raise HostOrchestrationError(
                "TOFU enrollment request must explicitly select tofu_unverified"
            )
        if raw["tofu_unverified_acknowledgement"] != TOFU_UNVERIFIED_ACKNOWLEDGEMENT:
            raise HostOrchestrationError(
                "TOFU enrollment request lacks the exact unverified acknowledgement"
            )
        host = _require_canonical_ip_literal(raw["host"], field_name="host")
        port = raw["port"]
        if (
            not isinstance(port, int)
            or isinstance(port, bool)
            or not 1 <= port <= 65535
        ):
            raise HostOrchestrationError("port must be an integer from 1 through 65535")
        known_hosts_path = _require_literal_openssh_path(
            _require_nonempty_str(raw["known_hosts_path"], "known_hosts_path"),
            label="known_hosts_path",
        )
        receipt_path = _require_unambiguous_absolute_local_path(
            _require_nonempty_str(raw["receipt_path"], "receipt_path"),
            label="receipt_path",
        )
        if known_hosts_path == receipt_path:
            raise HostOrchestrationError(
                "known_hosts_path and receipt_path must be different"
            )
        _require_private_parent(known_hosts_path, label="known_hosts_path")
        _require_private_parent(receipt_path, label="receipt_path")
        _require_private_key_permissions(known_hosts_path, label="known_hosts_path")
        try:
            if known_hosts_path.stat().st_size != 0:
                raise HostOrchestrationError(
                    "known_hosts_path must be a fresh empty file"
                )
        except OSError as exc:
            raise HostOrchestrationError(
                f"known_hosts_path could not be inspected: {exc}"
            ) from exc
        if receipt_path.exists() or receipt_path.is_symlink():
            raise HostOrchestrationError(
                "receipt_path must not already exist or be a symlink"
            )
        return cls(
            host=host,
            port=port,
            known_hosts_path=known_hosts_path,
            receipt_path=receipt_path,
        )


@dataclass(frozen=True)
class TofuEnrollmentReceipt:
    host: str = field(repr=False)
    port: int = field(repr=False)
    host_key_ed25519_base64: str = field(repr=False)
    host_key_fingerprint_sha256: str
    observed_at: datetime
    known_hosts_path: Path = field(repr=False)
    known_hosts_sha256: str
    receipt_sha256: str

    @classmethod
    def from_dict(cls, raw: Any) -> TofuEnrollmentReceipt:
        required = {
            "schema_version",
            "policy",
            "provider_identity_independently_authenticated",
            "identity_statement",
            "endpoint",
            "host_key",
            "observed_at",
            "tool",
            "known_hosts",
            "receipt_sha256",
        }
        if not isinstance(raw, dict) or set(raw) != required:
            raise HostOrchestrationError(
                "TOFU enrollment receipt keys differ from the required set"
            )
        if raw["schema_version"] != TOFU_ENROLLMENT_RECEIPT_SCHEMA_VERSION:
            raise HostOrchestrationError(
                "TOFU enrollment receipt schema_version is unsupported"
            )
        if raw["policy"] != HostKeyTrustPolicy.TOFU_UNVERIFIED.value:
            raise HostOrchestrationError(
                "TOFU enrollment receipt policy must be tofu_unverified"
            )
        if raw["provider_identity_independently_authenticated"] is not False:
            raise HostOrchestrationError(
                "TOFU enrollment receipt must deny independent provider identity"
            )
        if raw["identity_statement"] != TOFU_IDENTITY_STATEMENT:
            raise HostOrchestrationError(
                "TOFU enrollment receipt identity statement is invalid"
            )
        endpoint = raw["endpoint"]
        if not isinstance(endpoint, dict) or set(endpoint) != {"host", "port"}:
            raise HostOrchestrationError(
                "TOFU enrollment receipt endpoint is malformed"
            )
        host = _require_canonical_ip_literal(
            endpoint["host"], field_name="endpoint.host"
        )
        port = endpoint["port"]
        if (
            not isinstance(port, int)
            or isinstance(port, bool)
            or not 1 <= port <= 65535
        ):
            raise HostOrchestrationError(
                "TOFU enrollment receipt endpoint port is invalid"
            )
        host_key = raw["host_key"]
        if not isinstance(host_key, dict) or set(host_key) != {
            "algorithm",
            "base64",
            "fingerprint_sha256",
        }:
            raise HostOrchestrationError(
                "TOFU enrollment receipt host key is malformed"
            )
        if host_key["algorithm"] != "ssh-ed25519":
            raise HostOrchestrationError(
                "TOFU enrollment receipt host key must be ssh-ed25519"
            )
        key_blob = _decode_ed25519_public_key(host_key["base64"])
        fingerprint = openssh_sha256_fingerprint(key_blob)
        if (
            _OPENSSH_SHA256_FINGERPRINT.fullmatch(str(host_key["fingerprint_sha256"]))
            is None
            or host_key["fingerprint_sha256"] != fingerprint
        ):
            raise HostOrchestrationError(
                "TOFU enrollment receipt fingerprint does not match its key"
            )
        observed_at = _parse_utc(raw["observed_at"], field_name="observed_at")
        tool = raw["tool"]
        expected_argv = [
            SSH_KEYSCAN_PATH,
            "-T",
            str(SSH_KEYSCAN_CONNECT_TIMEOUT_SECONDS),
            "-t",
            "ed25519",
            "-p",
            str(port),
            host,
        ]
        if tool != {
            "path": SSH_KEYSCAN_PATH,
            "argv": expected_argv,
            "environment": SSH_KEYSCAN_ENVIRONMENT,
            "process_timeout_seconds": SSH_KEYSCAN_PROCESS_TIMEOUT_SECONDS,
        }:
            raise HostOrchestrationError(
                "TOFU enrollment receipt tool provenance is invalid"
            )
        known_hosts = raw["known_hosts"]
        if not isinstance(known_hosts, dict) or set(known_hosts) != {
            "path",
            "content_sha256",
        }:
            raise HostOrchestrationError(
                "TOFU enrollment receipt known_hosts binding is malformed"
            )
        known_hosts_path = _require_literal_openssh_path(
            _require_nonempty_str(known_hosts["path"], "known_hosts.path"),
            label="known_hosts.path",
        )
        known_hosts_sha256 = _require_pattern(
            known_hosts["content_sha256"],
            _SHA256_HEX,
            field_name="known_hosts.content_sha256",
        )
        unsealed = {key: value for key, value in raw.items() if key != "receipt_sha256"}
        receipt_sha256 = _require_pattern(
            raw["receipt_sha256"], _SHA256_HEX, field_name="receipt_sha256"
        )
        if sha256_json(unsealed) != receipt_sha256:
            raise HostOrchestrationError(
                "TOFU enrollment receipt does not verify against its own content"
            )
        return cls(
            host=host,
            port=port,
            host_key_ed25519_base64=host_key["base64"],
            host_key_fingerprint_sha256=fingerprint,
            observed_at=observed_at,
            known_hosts_path=known_hosts_path,
            known_hosts_sha256=known_hosts_sha256,
            receipt_sha256=receipt_sha256,
        )

    @classmethod
    def read(cls, path: Path) -> TofuEnrollmentReceipt:
        _require_not_group_or_world_readable(path, label="TOFU enrollment receipt")
        try:
            raw = json.loads(
                read_bounded_regular_text(path, MAX_TOFU_ARTIFACT_BYTES),
                parse_constant=reject_non_finite_json_constant,
            )
        except (OSError, ArtifactReadError, ValueError, RecursionError) as exc:
            raise HostOrchestrationError(
                f"TOFU enrollment receipt could not be read safely: {exc}"
            ) from exc
        return cls.from_dict(raw)


_PROVIDER_PINNED_CONFIG_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "host",
        "port",
        "user",
        "docker_execution_mode",
        "private_key_path",
        "known_hosts_path",
        "remote_workspace",
        "authorized_key_marker",
        "local_evidence_dir",
        "local_runner_archive",
    }
)

_TOFU_CONFIG_REQUIRED_KEYS = frozenset(
    {
        *_PROVIDER_PINNED_CONFIG_REQUIRED_KEYS,
        "host_key_trust_policy",
        "host_key_ed25519_base64",
        "host_key_fingerprint_sha256",
        "known_hosts_sha256",
        "tofu_enrollment_receipt_path",
        "tofu_enrollment_receipt_sha256",
        "tofu_unverified_acknowledgement",
    }
)


class DockerExecutionMode(str, Enum):  # noqa: UP042 - StrEnum changes str()
    """One preregistered, immutable way to invoke Docker on the remote host."""

    DIRECT = "direct"
    SUDO_NONINTERACTIVE = "sudo_noninteractive"

    @classmethod
    def parse(cls, value: Any) -> DockerExecutionMode:
        if not isinstance(value, str):
            raise HostOrchestrationError("docker_execution_mode must be a string")
        try:
            return cls(value)
        except ValueError as exc:
            raise HostOrchestrationError(
                "docker_execution_mode must be 'direct' or 'sudo_noninteractive'"
            ) from exc


def docker_execution_config_sha256(mode: DockerExecutionMode) -> str:
    """Hash the complete non-secret Docker execution policy in config schema 2."""

    return sha256_json(
        {
            "schema_version": PROTECTED_CONFIG_SCHEMA_VERSION,
            "docker_execution_mode": mode.value,
        }
    )


@dataclass(frozen=True)
class ProtectedExecutionConfig:
    """Private execution inputs, loaded only from one protected file path.

    Every sensitive field is ``repr=False`` so it can never appear in a
    default repr, an exception's default ``str()``, or an accidental log
    line; :meth:`public_record` is the only representation meant to feed
    anything persisted, and it omits every field below entirely.
    """

    host: str = field(repr=False)
    port: int = field(repr=False)
    user: str = field(repr=False)
    host_key_trust_policy: HostKeyTrustPolicy
    docker_execution_mode: DockerExecutionMode
    private_key_path: Path = field(repr=False)
    known_hosts_path: Path = field(repr=False)
    remote_workspace: str = field(repr=False)
    authorized_key_marker: str = field(repr=False)
    local_evidence_dir: Path = field(repr=False)
    local_runner_archive: Path = field(repr=False)
    host_key_ed25519_base64: str | None = field(default=None, repr=False)
    host_key_fingerprint_sha256: str | None = field(default=None, repr=False)
    known_hosts_sha256: str | None = field(default=None, repr=False)
    tofu_enrollment_receipt_path: Path | None = field(default=None, repr=False)
    tofu_enrollment_receipt_sha256: str | None = field(default=None, repr=False)

    @classmethod
    def load(cls, path: Path) -> ProtectedExecutionConfig:
        """Load and fully validate the protected execution config file.

        Requires: the config file itself is a bounded, non-symlink, regular
        file that is not group/world-readable; every referenced path is
        independently validated (private key mode exactly ``0600``, known
        hosts not group/world-readable, both non-symlink regular files); the
        JSON object has *exactly* the required key set (no more, no less);
        and every value is independently shape-checked.
        """

        _require_not_group_or_world_readable(path, label="protected execution config")
        try:
            text = read_bounded_regular_text(path, MAX_CONFIG_ARTIFACT_BYTES)
            payload = json.loads(text, parse_constant=reject_non_finite_json_constant)
        except (OSError, ArtifactReadError, ValueError, RecursionError) as exc:
            raise HostOrchestrationError(
                f"protected execution config could not be read safely: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise HostOrchestrationError("protected execution config must be an object")
        schema_version = payload.get("schema_version")
        required_keys = (
            _PROVIDER_PINNED_CONFIG_REQUIRED_KEYS
            if schema_version == PROVIDER_PINNED_CONFIG_SCHEMA_VERSION
            else (
                _TOFU_CONFIG_REQUIRED_KEYS
                if schema_version == TOFU_CONFIG_SCHEMA_VERSION
                else frozenset()
            )
        )
        if not required_keys or set(payload) != required_keys:
            missing = sorted(required_keys - set(payload))
            extra = sorted(set(payload) - required_keys)
            raise HostOrchestrationError(
                "protected execution config keys differ from the required set "
                f"(missing={missing}, extra={extra})"
            )
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ProtectedExecutionConfig:
        schema_version = payload.get("schema_version")
        if schema_version == PROVIDER_PINNED_CONFIG_SCHEMA_VERSION:
            required_keys = _PROVIDER_PINNED_CONFIG_REQUIRED_KEYS
            host_key_trust_policy = HostKeyTrustPolicy.PROVIDER_PINNED
        elif schema_version == TOFU_CONFIG_SCHEMA_VERSION:
            required_keys = _TOFU_CONFIG_REQUIRED_KEYS
            host_key_trust_policy = HostKeyTrustPolicy.parse(
                payload.get("host_key_trust_policy")
            )
            if host_key_trust_policy is not HostKeyTrustPolicy.TOFU_UNVERIFIED:
                raise HostOrchestrationError(
                    "protected execution config schema 3 is reserved for explicit "
                    "tofu_unverified enrollment"
                )
        else:
            raise HostOrchestrationError(
                "protected execution config schema_version is unsupported"
            )
        if set(payload) != required_keys:
            raise HostOrchestrationError(
                "protected execution config keys differ from the required set"
            )
        host = payload["host"]
        user = payload["user"]
        port = payload["port"]
        docker_execution_mode = DockerExecutionMode.parse(
            payload["docker_execution_mode"]
        )
        if not isinstance(host, str) or _SAFE_HOSTNAME_OR_IP.fullmatch(host) is None:
            raise HostOrchestrationError("host must be a safe hostname or IP literal")
        if (
            not isinstance(port, int)
            or isinstance(port, bool)
            or not 1 <= port <= 65535
        ):
            raise HostOrchestrationError("port must be an integer from 1 through 65535")
        if not isinstance(user, str) or _SAFE_USER.fullmatch(user) is None:
            raise HostOrchestrationError("user must be a safe POSIX user name")
        private_key_path = _require_literal_openssh_path(
            _require_nonempty_str(payload["private_key_path"], "private_key_path"),
            label="private_key_path",
        )
        known_hosts_path = _require_literal_openssh_path(
            _require_nonempty_str(payload["known_hosts_path"], "known_hosts_path"),
            label="known_hosts_path",
        )
        _require_trusted_ancestry(private_key_path, label="private_key_path")
        _require_trusted_ancestry(known_hosts_path, label="known_hosts_path")
        _require_private_key_permissions(private_key_path, label="private_key_path")
        _require_not_group_or_world_readable(known_hosts_path, label="known_hosts_path")
        remote_workspace = _require_safe_remote_path(
            payload["remote_workspace"], field_name="remote_workspace"
        )
        authorized_key_marker = _require_label(
            payload["authorized_key_marker"], field_name="authorized_key_marker"
        )
        local_evidence_dir = _require_unambiguous_absolute_local_path(
            _require_nonempty_str(payload["local_evidence_dir"], "local_evidence_dir"),
            label="local_evidence_dir",
        )
        local_runner_archive = _require_unambiguous_absolute_local_path(
            _require_nonempty_str(
                payload["local_runner_archive"], "local_runner_archive"
            ),
            label="local_runner_archive",
        )
        if local_runner_archive.exists():
            _require_safe_regular_file(
                local_runner_archive, label="local_runner_archive"
            )
        if local_evidence_dir.exists() and local_evidence_dir.is_symlink():
            raise HostOrchestrationError("local_evidence_dir must not be a symlink")

        host_key_ed25519_base64: str | None = None
        host_key_fingerprint_sha256: str | None = None
        known_hosts_sha256: str | None = None
        tofu_enrollment_receipt_path: Path | None = None
        tofu_enrollment_receipt_sha256: str | None = None
        if host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED:
            if (
                payload["tofu_unverified_acknowledgement"]
                != TOFU_UNVERIFIED_ACKNOWLEDGEMENT
            ):
                raise HostOrchestrationError(
                    "protected execution config lacks the exact TOFU unverified "
                    "acknowledgement"
                )
            host = _require_canonical_ip_literal(host, field_name="host")
            key_blob = _decode_ed25519_public_key(payload["host_key_ed25519_base64"])
            host_key_ed25519_base64 = payload["host_key_ed25519_base64"]
            host_key_fingerprint_sha256 = _require_pattern(
                payload["host_key_fingerprint_sha256"],
                _OPENSSH_SHA256_FINGERPRINT,
                field_name="host_key_fingerprint_sha256",
            )
            if host_key_fingerprint_sha256 != openssh_sha256_fingerprint(key_blob):
                raise HostOrchestrationError(
                    "host_key_fingerprint_sha256 does not match the ED25519 key"
                )
            known_hosts_sha256 = _require_pattern(
                payload["known_hosts_sha256"],
                _SHA256_HEX,
                field_name="known_hosts_sha256",
            )
            tofu_enrollment_receipt_path = _require_unambiguous_absolute_local_path(
                _require_nonempty_str(
                    payload["tofu_enrollment_receipt_path"],
                    "tofu_enrollment_receipt_path",
                ),
                label="tofu_enrollment_receipt_path",
            )
            _require_private_parent(known_hosts_path, label="known_hosts_path")
            _require_private_parent(
                tofu_enrollment_receipt_path,
                label="tofu_enrollment_receipt_path",
            )
            tofu_enrollment_receipt_sha256 = _require_pattern(
                payload["tofu_enrollment_receipt_sha256"],
                _SHA256_HEX,
                field_name="tofu_enrollment_receipt_sha256",
            )
            receipt = TofuEnrollmentReceipt.read(tofu_enrollment_receipt_path)
            expected_known_hosts = (
                f"{openssh_known_hosts_host_token(host, port)} "
                f"ssh-ed25519 {host_key_ed25519_base64}\n"
            ).encode("ascii")
            try:
                actual_known_hosts = read_bounded_regular_bytes(
                    known_hosts_path, MAX_TOFU_ARTIFACT_BYTES
                )
            except (OSError, ArtifactReadError) as exc:
                raise HostOrchestrationError(
                    f"known_hosts_path could not be read safely: {exc}"
                ) from exc
            actual_known_hosts_sha256 = hashlib.sha256(actual_known_hosts).hexdigest()
            mismatches = []
            if actual_known_hosts != expected_known_hosts:
                mismatches.append("known_hosts content")
            if actual_known_hosts_sha256 != known_hosts_sha256:
                mismatches.append("known_hosts_sha256")
            if receipt.host != host or receipt.port != port:
                mismatches.append("endpoint")
            if receipt.known_hosts_path != known_hosts_path:
                mismatches.append("known_hosts path")
            if receipt.host_key_ed25519_base64 != host_key_ed25519_base64:
                mismatches.append("ED25519 key")
            if receipt.host_key_fingerprint_sha256 != host_key_fingerprint_sha256:
                mismatches.append("fingerprint")
            if receipt.known_hosts_sha256 != known_hosts_sha256:
                mismatches.append("receipt known_hosts digest")
            if receipt.receipt_sha256 != tofu_enrollment_receipt_sha256:
                mismatches.append("receipt digest")
            if mismatches:
                raise HostOrchestrationError(
                    "TOFU enrollment bindings do not match the protected config: "
                    + ", ".join(mismatches)
                )
        return cls(
            host=host,
            port=port,
            user=user,
            host_key_trust_policy=host_key_trust_policy,
            docker_execution_mode=docker_execution_mode,
            private_key_path=private_key_path,
            known_hosts_path=known_hosts_path,
            remote_workspace=remote_workspace,
            authorized_key_marker=authorized_key_marker,
            local_evidence_dir=local_evidence_dir,
            local_runner_archive=local_runner_archive,
            host_key_ed25519_base64=host_key_ed25519_base64,
            host_key_fingerprint_sha256=host_key_fingerprint_sha256,
            known_hosts_sha256=known_hosts_sha256,
            tofu_enrollment_receipt_path=tofu_enrollment_receipt_path,
            tofu_enrollment_receipt_sha256=tofu_enrollment_receipt_sha256,
        )

    def public_record(self) -> dict[str, Any]:
        """Publication/evidence-safe view: no host/user/key/known-hosts/paths."""

        record: dict[str, Any] = {
            "schema_version": (
                TOFU_CONFIG_SCHEMA_VERSION
                if self.host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED
                else PROVIDER_PINNED_CONFIG_SCHEMA_VERSION
            ),
            "source": "protected_execution_config",
            "docker_execution_mode": self.docker_execution_mode.value,
            "docker_execution_config_sha256": docker_execution_config_sha256(
                self.docker_execution_mode
            ),
        }
        if self.host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED:
            record.update(
                {
                    "host_key_trust_policy": self.host_key_trust_policy.value,
                    "provider_identity_independently_authenticated": False,
                    "tofu_enrollment_receipt_sha256": (
                        self.tofu_enrollment_receipt_sha256
                    ),
                }
            )
        return record

    def host_key_trust_binding_sha256(self) -> str:
        if self.host_key_trust_policy is HostKeyTrustPolicy.PROVIDER_PINNED:
            return sha256_json(
                {"host_key_trust_policy": HostKeyTrustPolicy.PROVIDER_PINNED.value}
            )
        assert self.host_key_ed25519_base64 is not None
        assert self.host_key_fingerprint_sha256 is not None
        assert self.known_hosts_sha256 is not None
        assert self.tofu_enrollment_receipt_sha256 is not None
        return sha256_json(
            {
                "host_key_trust_policy": self.host_key_trust_policy.value,
                "endpoint": {"host": self.host, "port": self.port},
                "host_key_ed25519_base64": self.host_key_ed25519_base64,
                "host_key_fingerprint_sha256": self.host_key_fingerprint_sha256,
                "known_hosts_sha256": self.known_hosts_sha256,
                "tofu_enrollment_receipt_sha256": (self.tofu_enrollment_receipt_sha256),
                "tofu_unverified_acknowledgement": TOFU_UNVERIFIED_ACKNOWLEDGEMENT,
            }
        )


def _require_nonempty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HostOrchestrationError(f"{field_name} must be a non-empty string")
    return value


# ---------------------------------------------------------------------------
# Fixed, protocol-invariant stage-duration ledger (durations only -- no
# absolute clock, and in particular none of the plan's already-terminated
# VM's specific timestamps, is ever hardcoded as a default in this module).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetStage:
    """One row of the fixed stage-duration ledger, in execution order."""

    name: str
    allowance_minutes: int


#: The plan's "One-attempt staging and runtime schedule" table, expressed as
#: durations. The authorization supplies its operational cutoff explicitly;
#: boot time, rate, and cap independently impose an absolute ceiling.
BUDGET_STAGES: tuple[BudgetStage, ...] = (
    BudgetStage("existing_preflight_planning_reserve", 15),
    BudgetStage("approval_handoff_ssh_identity_source_transfer", 5),
    BudgetStage("image_pull_rebuild_inspect_attestation", 20),
    BudgetStage("model_acquisition_verification", 40),
    BudgetStage("no_warmup_canary_event_feasibility_gate", 15),
    BudgetStage("four_fresh_ab_lifecycle_pairs", 60),
    BudgetStage("fixed_eviction_lane", 10),
    BudgetStage("private_verify_redact_report_export", 10),
    BudgetStage("transfer_verify_cleanup_shutdown_handoff", 35),
)

#: Cumulative minutes from boot through (and including) the stage whose name
#: this maps to.
_CUMULATIVE_MINUTES: dict[str, int] = {}
_running_total = 0
for _entry in BUDGET_STAGES:
    _running_total += _entry.allowance_minutes
    _CUMULATIVE_MINUTES[_entry.name] = _running_total
STOP_STARTING_NEW_WORK_MINUTES = _CUMULATIVE_MINUTES[
    "private_verify_redact_report_export"
]
TEARDOWN_COMPLETE_MINUTES = _CUMULATIVE_MINUTES[
    "transfer_verify_cleanup_shutdown_handoff"
]
CLEANUP_RESERVE_MINUTES = TEARDOWN_COMPLETE_MINUTES - STOP_STARTING_NEW_WORK_MINUTES
assert STOP_STARTING_NEW_WORK_MINUTES == 175
assert TEARDOWN_COMPLETE_MINUTES == 210
assert CLEANUP_RESERVE_MINUTES == 35
del _running_total, _entry


def stage_index(name: str) -> int:
    for index, entry in enumerate(BUDGET_STAGES):
        if entry.name == name:
            return index
    raise HostOrchestrationError(f"unknown budget stage: {name!r}")


def remaining_reserve_minutes(from_stage_index: int) -> int:
    """Sum of every stage's allowance from ``from_stage_index`` onward."""

    if not 0 <= from_stage_index < len(BUDGET_STAGES):
        raise HostOrchestrationError(f"stage index {from_stage_index} is out of range")
    return sum(entry.allowance_minutes for entry in BUDGET_STAGES[from_stage_index:])


@dataclass(frozen=True)
class RunCutoffs:
    """Explicit operational cutoff bounded by the boot-derived cost cap."""

    billing_started_at: datetime
    operational_cutoff: datetime
    teardown_complete_cutoff: datetime
    absolute_cap_cutoff: datetime

    def stage_budget_ok(self, now: datetime, from_stage_index: int) -> bool:
        """The plan's gate: ``now + every remaining mandatory reserve <= cutoff``."""

        projected = now + timedelta(minutes=remaining_reserve_minutes(from_stage_index))
        return projected <= min(self.teardown_complete_cutoff, self.absolute_cap_cutoff)

    def may_start_new_experiment_work(self, now: datetime) -> bool:
        return now <= self.operational_cutoff


def absolute_cap_cutoff(
    billing_started_at: datetime,
    rate_usd_per_hour: Decimal,
    total_cap_usd: Decimal,
) -> datetime:
    """Return the latest instant below the list-rate cap, rounded down to µs."""

    if rate_usd_per_hour <= 0 or total_cap_usd <= 0:
        raise HostOrchestrationError("rate and total cap must both be positive")
    elapsed_microseconds = (
        total_cap_usd / rate_usd_per_hour * Decimal(3600) * Decimal(1_000_000)
    ).to_integral_value(rounding=ROUND_FLOOR)
    return billing_started_at + timedelta(microseconds=int(elapsed_microseconds))


def compute_cutoffs(
    billing_started_at: datetime,
    operational_cutoff: datetime,
    cleanup_reserve_minutes: int,
    rate_usd_per_hour: Decimal,
    total_cap_usd: Decimal,
) -> RunCutoffs:
    """Combine explicit run authority with the boot-derived absolute cap."""

    teardown_complete_cutoff = operational_cutoff + timedelta(
        minutes=cleanup_reserve_minutes
    )
    return RunCutoffs(
        billing_started_at=billing_started_at,
        operational_cutoff=operational_cutoff,
        teardown_complete_cutoff=teardown_complete_cutoff,
        absolute_cap_cutoff=absolute_cap_cutoff(
            billing_started_at, rate_usd_per_hour, total_cap_usd
        ),
    )


def list_rate_cost_usd(elapsed_minutes: Decimal, rate_usd_per_hour: Decimal) -> Decimal:
    if elapsed_minutes < 0:
        raise HostOrchestrationError("elapsed_minutes must not be negative")
    return (elapsed_minutes / Decimal(60) * rate_usd_per_hour).quantize(
        Decimal("0.000001"), rounding=ROUND_HALF_EVEN
    )


# ---------------------------------------------------------------------------
# Explicit, self-sealed run authorization.
# ---------------------------------------------------------------------------

AUTHORIZATION_SCHEMA_VERSION = "3"
TOFU_AUTHORIZATION_SCHEMA_VERSION = "4"
AUTHORIZATION_SIGNER_IDENTITY = "vllm-kv-truth-coordinator"
AUTHORIZATION_SIGNATURE_NAMESPACE = "llmtracefx-vllm-kv-truth-authorization-v3"
TOFU_AUTHORIZATION_SIGNATURE_NAMESPACE = "llmtracefx-vllm-kv-truth-authorization-v4"

_AUTHORIZATION_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "repository_head",
        "base_image_reference",
        "derived_image_source_digest",
        "vllm_version",
        "vllm_commit",
        "model_id",
        "model_revision",
        "model_inventory_sha256",
        "model_download_package",
        "model_download_version",
        "model_download_interface",
        "model_download_source",
        "gpu_expected_count",
        "gpu_expected_name",
        "gpu_expected_driver",
        "gpu_expected_memory_mib",
        "docker_execution_mode",
        "docker_execution_config_sha256",
        "rate_usd_per_hour",
        "total_cap_usd",
        "billing_started_at",
        "operational_cutoff",
        "cleanup_reserve_minutes",
        "authorized_at",
        "authorization_expiry",
        "automatic_retries",
        "replacement_allowed",
        "nonce",
        "authorization_sha256",
    }
)
_AUTHORIZATION_OPTIONAL_SIGNATURE_KEYS = frozenset(
    {"signature_path", "authorized_signers_path"}
)
_TOFU_AUTHORIZATION_REQUIRED_KEYS = frozenset(
    {
        *_AUTHORIZATION_REQUIRED_KEYS,
        "host_key_trust_policy",
        "host_key_ed25519_sha256",
        "host_key_fingerprint_sha256",
        "known_hosts_sha256",
        "tofu_enrollment_receipt_sha256",
        "host_key_trust_binding_sha256",
        "tofu_unverified_acknowledgement",
    }
)


def _model_inventory_sha256() -> str:
    """The real, current SHA-256 of the committed model conversion manifest.

    Read fresh every time (never cached across a process's lifetime) so a
    change to the committed manifest is always reflected; bounded and
    symlink-safe via :func:`read_bounded_regular_bytes`.
    """

    raw = read_bounded_regular_bytes(
        MODEL_CONVERSION_MANIFEST_PATH, MAX_MANIFEST_ARTIFACT_BYTES
    )
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class RunAuthorization:
    """Explicit, signed authority for one future one-attempt remote run.

    Every field the plan requires this authorization to bind is present and
    independently validated in :meth:`from_dict`; there is no path that
    fills in a default for ``repository_head``, ``billing_started_at``, or
    any cutoff from this module's own constants -- those are exactly the
    "no old terminated-VM times may be defaults" facts this dataclass exists
    to keep caller-supplied and explicit.
    """

    repository_head: str
    derived_image_source_digest: str
    model_inventory_sha256: str
    gpu_expected_count: int
    docker_execution_mode: DockerExecutionMode
    docker_execution_config_sha256: str
    rate_usd_per_hour: Decimal
    total_cap_usd: Decimal
    billing_started_at: datetime
    operational_cutoff: datetime
    cleanup_reserve_minutes: int
    authorized_at: datetime
    authorization_expiry: datetime
    nonce: str
    authorization_sha256: str
    host_key_trust_policy: HostKeyTrustPolicy = HostKeyTrustPolicy.PROVIDER_PINNED
    host_key_ed25519_sha256: str | None = field(default=None, repr=False)
    host_key_fingerprint_sha256: str | None = field(default=None, repr=False)
    known_hosts_sha256: str | None = field(default=None, repr=False)
    tofu_enrollment_receipt_sha256: str | None = field(default=None, repr=False)
    host_key_trust_binding_sha256: str | None = field(default=None, repr=False)
    signature_path: Path | None = field(default=None, repr=False)
    authorized_signers_path: Path | None = field(default=None, repr=False)

    @property
    def cutoffs(self) -> RunCutoffs:
        return compute_cutoffs(
            self.billing_started_at,
            self.operational_cutoff,
            self.cleanup_reserve_minutes,
            self.rate_usd_per_hour,
            self.total_cap_usd,
        )

    def is_within_validity_window(self, now: datetime) -> bool:
        return self.authorized_at <= now <= self.authorization_expiry

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": (
                TOFU_AUTHORIZATION_SCHEMA_VERSION
                if self.host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED
                else AUTHORIZATION_SCHEMA_VERSION
            ),
            "protocol_id": PROTOCOL_ID,
            "repository_head": self.repository_head,
            "base_image_reference": BASE_IMAGE_REFERENCE,
            "derived_image_source_digest": self.derived_image_source_digest,
            "vllm_version": REQUIRED_VLLM_VERSION,
            "vllm_commit": REQUIRED_VLLM_COMMIT,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_inventory_sha256": self.model_inventory_sha256,
            "model_download_package": DOWNLOADER_PACKAGE,
            "model_download_version": DOWNLOADER_VERSION,
            "model_download_interface": DOWNLOADER_INTERFACE,
            "model_download_source": DOWNLOADER_SOURCE,
            "gpu_expected_count": self.gpu_expected_count,
            "gpu_expected_name": EXPECTED_GPU_NAME,
            "gpu_expected_driver": EXPECTED_DRIVER,
            "gpu_expected_memory_mib": EXPECTED_MEMORY_MIB,
            "docker_execution_mode": self.docker_execution_mode.value,
            "docker_execution_config_sha256": self.docker_execution_config_sha256,
            "rate_usd_per_hour": _money_str(self.rate_usd_per_hour),
            "total_cap_usd": _money_str(self.total_cap_usd),
            "billing_started_at": _canonical_timestamp(self.billing_started_at),
            "operational_cutoff": _canonical_timestamp(self.operational_cutoff),
            "cleanup_reserve_minutes": self.cleanup_reserve_minutes,
            "authorized_at": _canonical_timestamp(self.authorized_at),
            "authorization_expiry": _canonical_timestamp(self.authorization_expiry),
            "automatic_retries": 0,
            "replacement_allowed": False,
            "nonce": self.nonce,
            "authorization_sha256": self.authorization_sha256,
        }
        if self.host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED:
            payload.update(
                {
                    "host_key_trust_policy": self.host_key_trust_policy.value,
                    "host_key_ed25519_sha256": self.host_key_ed25519_sha256,
                    "host_key_fingerprint_sha256": (self.host_key_fingerprint_sha256),
                    "known_hosts_sha256": self.known_hosts_sha256,
                    "tofu_enrollment_receipt_sha256": (
                        self.tofu_enrollment_receipt_sha256
                    ),
                    "host_key_trust_binding_sha256": (
                        self.host_key_trust_binding_sha256
                    ),
                    "tofu_unverified_acknowledgement": (
                        TOFU_UNVERIFIED_ACKNOWLEDGEMENT
                    ),
                }
            )
        return payload

    @classmethod
    def from_dict(
        cls, data: Any, *, verify_model_inventory: bool = True
    ) -> RunAuthorization:
        if not isinstance(data, dict):
            raise HostOrchestrationError("authorization must be a JSON object")
        schema_version = data.get("schema_version")
        if schema_version == AUTHORIZATION_SCHEMA_VERSION:
            required_keys = _AUTHORIZATION_REQUIRED_KEYS
            host_key_trust_policy = HostKeyTrustPolicy.PROVIDER_PINNED
        elif schema_version == TOFU_AUTHORIZATION_SCHEMA_VERSION:
            required_keys = _TOFU_AUTHORIZATION_REQUIRED_KEYS
            host_key_trust_policy = HostKeyTrustPolicy.parse(
                data.get("host_key_trust_policy")
            )
            if host_key_trust_policy is not HostKeyTrustPolicy.TOFU_UNVERIFIED:
                raise HostOrchestrationError(
                    "authorization schema 4 is reserved for explicit "
                    "tofu_unverified enrollment"
                )
        else:
            raise HostOrchestrationError(
                "authorization 'schema_version' does not match the approved "
                "protocol envelope"
            )
        observed_keys = set(data)
        if observed_keys != required_keys:
            signed_extra = observed_keys - required_keys
            if signed_extra and (
                signed_extra != _AUTHORIZATION_OPTIONAL_SIGNATURE_KEYS
                or observed_keys - signed_extra != required_keys
            ):
                raise HostOrchestrationError(
                    "authorization keys differ from the required set "
                    "(optional signature fields must both be present together)"
                )
            if not signed_extra:
                raise HostOrchestrationError(
                    "authorization keys differ from the required set"
                )

        fixed = {
            "schema_version": schema_version,
            "protocol_id": PROTOCOL_ID,
            "base_image_reference": BASE_IMAGE_REFERENCE,
            "vllm_version": REQUIRED_VLLM_VERSION,
            "vllm_commit": REQUIRED_VLLM_COMMIT,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_download_package": DOWNLOADER_PACKAGE,
            "model_download_version": DOWNLOADER_VERSION,
            "model_download_interface": DOWNLOADER_INTERFACE,
            "model_download_source": DOWNLOADER_SOURCE,
            "gpu_expected_name": EXPECTED_GPU_NAME,
            "gpu_expected_driver": EXPECTED_DRIVER,
            "gpu_expected_memory_mib": EXPECTED_MEMORY_MIB,
            "automatic_retries": 0,
            "replacement_allowed": False,
        }
        for key, expected in fixed.items():
            if data.get(key) != expected:
                raise HostOrchestrationError(
                    f"authorization {key!r} does not match the approved protocol "
                    "envelope"
                )

        repository_head = _require_pattern(
            data["repository_head"], _COMMIT_HEX, field_name="repository_head"
        )
        derived_image_source_digest = _require_pattern(
            data["derived_image_source_digest"],
            _SHA256_REF,
            field_name="derived_image_source_digest",
        )
        model_inventory_sha256 = _require_pattern(
            data["model_inventory_sha256"],
            _SHA256_HEX,
            field_name="model_inventory_sha256",
        )
        if verify_model_inventory:
            actual = _model_inventory_sha256()
            if model_inventory_sha256 != actual:
                raise HostOrchestrationError(
                    "authorization model_inventory_sha256 does not match the "
                    "committed conversion manifest currently on disk"
                )
        gpu_expected_count = data["gpu_expected_count"]
        if not isinstance(gpu_expected_count, int) or isinstance(
            gpu_expected_count, bool
        ):
            raise HostOrchestrationError("gpu_expected_count must be an integer")
        if gpu_expected_count != 1:
            raise HostOrchestrationError(
                "gpu_expected_count must be exactly 1 for this fixed protocol "
                "(tensor_parallel_size=1, data_parallel_size=1)"
            )
        docker_execution_mode = DockerExecutionMode.parse(data["docker_execution_mode"])
        docker_execution_config_digest = _require_pattern(
            data["docker_execution_config_sha256"],
            _SHA256_HEX,
            field_name="docker_execution_config_sha256",
        )
        expected_docker_execution_config_digest = docker_execution_config_sha256(
            docker_execution_mode
        )
        if docker_execution_config_digest != expected_docker_execution_config_digest:
            raise HostOrchestrationError(
                "docker_execution_config_sha256 does not match docker_execution_mode"
            )
        rate_usd_per_hour = _canonical_decimal(
            data["rate_usd_per_hour"], field_name="rate_usd_per_hour"
        )
        total_cap_usd = _canonical_decimal(
            data["total_cap_usd"], field_name="total_cap_usd"
        )
        minimum_cap = list_rate_cost_usd(
            Decimal(TEARDOWN_COMPLETE_MINUTES), rate_usd_per_hour
        )
        if total_cap_usd < minimum_cap:
            raise HostOrchestrationError(
                "total_cap_usd is below the cost of completing every mandatory "
                "stage at the authorized rate"
            )
        billing_started_at = _parse_utc(
            data["billing_started_at"], field_name="billing_started_at"
        )
        operational_cutoff = _parse_utc(
            data["operational_cutoff"], field_name="operational_cutoff"
        )
        cleanup_reserve_minutes = data["cleanup_reserve_minutes"]
        if (
            not isinstance(cleanup_reserve_minutes, int)
            or isinstance(cleanup_reserve_minutes, bool)
            or cleanup_reserve_minutes < CLEANUP_RESERVE_MINUTES
        ):
            raise HostOrchestrationError(
                "cleanup_reserve_minutes must be an integer at least equal to "
                f"the fixed {CLEANUP_RESERVE_MINUTES}-minute cleanup allowance"
            )
        authorized_at = _parse_utc(data["authorized_at"], field_name="authorized_at")
        authorization_expiry = _parse_utc(
            data["authorization_expiry"], field_name="authorization_expiry"
        )
        if authorized_at >= operational_cutoff:
            raise HostOrchestrationError(
                "authorized_at must be strictly before operational_cutoff"
            )
        if authorization_expiry <= authorized_at:
            raise HostOrchestrationError(
                "authorization_expiry must be strictly after authorized_at"
            )
        cutoffs = compute_cutoffs(
            billing_started_at,
            operational_cutoff,
            cleanup_reserve_minutes,
            rate_usd_per_hour,
            total_cap_usd,
        )
        if cutoffs.teardown_complete_cutoff > cutoffs.absolute_cap_cutoff:
            raise HostOrchestrationError(
                "operational_cutoff plus cleanup reserve exceeds the boot-derived "
                "absolute list-rate cap"
            )
        if authorization_expiry < cutoffs.teardown_complete_cutoff:
            raise HostOrchestrationError(
                "authorization_expiry must cover the complete cleanup window"
            )
        nonce = _require_pattern(data["nonce"], _NONCE_HEX, field_name="nonce")

        host_key_ed25519_sha256: str | None = None
        host_key_fingerprint_sha256: str | None = None
        known_hosts_sha256: str | None = None
        tofu_enrollment_receipt_sha256: str | None = None
        host_key_trust_binding_sha256: str | None = None
        if host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED:
            if (
                data["tofu_unverified_acknowledgement"]
                != TOFU_UNVERIFIED_ACKNOWLEDGEMENT
            ):
                raise HostOrchestrationError(
                    "authorization lacks the exact TOFU unverified acknowledgement"
                )
            host_key_ed25519_sha256 = _require_pattern(
                data["host_key_ed25519_sha256"],
                _SHA256_HEX,
                field_name="host_key_ed25519_sha256",
            )
            host_key_fingerprint_sha256 = _require_pattern(
                data["host_key_fingerprint_sha256"],
                _OPENSSH_SHA256_FINGERPRINT,
                field_name="host_key_fingerprint_sha256",
            )
            known_hosts_sha256 = _require_pattern(
                data["known_hosts_sha256"],
                _SHA256_HEX,
                field_name="known_hosts_sha256",
            )
            tofu_enrollment_receipt_sha256 = _require_pattern(
                data["tofu_enrollment_receipt_sha256"],
                _SHA256_HEX,
                field_name="tofu_enrollment_receipt_sha256",
            )
            host_key_trust_binding_sha256 = _require_pattern(
                data["host_key_trust_binding_sha256"],
                _SHA256_HEX,
                field_name="host_key_trust_binding_sha256",
            )

        expected_seal = sha256_json(
            {
                k: v
                for k, v in data.items()
                if k != "authorization_sha256"
                and k not in _AUTHORIZATION_OPTIONAL_SIGNATURE_KEYS
            }
        )
        if data.get("authorization_sha256") != expected_seal:
            raise HostOrchestrationError(
                "authorization_sha256 does not verify against its own content"
            )

        signature_path: Path | None = None
        authorized_signers_path: Path | None = None
        if _AUTHORIZATION_OPTIONAL_SIGNATURE_KEYS <= observed_keys:
            signature_path = _require_unambiguous_absolute_local_path(
                _require_nonempty_str(data["signature_path"], "signature_path"),
                label="signature_path",
            )
            authorized_signers_path = _require_unambiguous_absolute_local_path(
                _require_nonempty_str(
                    data["authorized_signers_path"], "authorized_signers_path"
                ),
                label="authorized_signers_path",
            )

        return cls(
            repository_head=repository_head,
            derived_image_source_digest=derived_image_source_digest,
            model_inventory_sha256=model_inventory_sha256,
            gpu_expected_count=gpu_expected_count,
            docker_execution_mode=docker_execution_mode,
            docker_execution_config_sha256=docker_execution_config_digest,
            rate_usd_per_hour=rate_usd_per_hour,
            total_cap_usd=total_cap_usd,
            billing_started_at=billing_started_at,
            operational_cutoff=operational_cutoff,
            cleanup_reserve_minutes=cleanup_reserve_minutes,
            authorized_at=authorized_at,
            authorization_expiry=authorization_expiry,
            nonce=nonce,
            authorization_sha256=data["authorization_sha256"],
            host_key_trust_policy=host_key_trust_policy,
            host_key_ed25519_sha256=host_key_ed25519_sha256,
            host_key_fingerprint_sha256=host_key_fingerprint_sha256,
            known_hosts_sha256=known_hosts_sha256,
            tofu_enrollment_receipt_sha256=tofu_enrollment_receipt_sha256,
            host_key_trust_binding_sha256=host_key_trust_binding_sha256,
            signature_path=signature_path,
            authorized_signers_path=authorized_signers_path,
        )

    @classmethod
    def read(cls, path: Path) -> RunAuthorization:
        try:
            text = read_bounded_regular_text(path, MAX_AUTHORIZATION_ARTIFACT_BYTES)
            payload = json.loads(text, parse_constant=reject_non_finite_json_constant)
        except (OSError, ArtifactReadError, ValueError, RecursionError) as exc:
            raise HostOrchestrationError(
                f"authorization could not be read safely: {exc}"
            ) from exc
        return cls.from_dict(payload)

    def redact(self) -> dict[str, Any]:
        """Publication-safe view: every field here is already a digest,
        commitment, timestamp, or non-sensitive identity value."""

        payload = self.to_dict()
        if self.host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED:
            for key in (
                "host_key_ed25519_sha256",
                "host_key_fingerprint_sha256",
                "known_hosts_sha256",
            ):
                del payload[key]
            payload["host_identity_fields_redacted"] = True
        return payload

    @property
    def signature_namespace(self) -> str:
        if self.host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED:
            return TOFU_AUTHORIZATION_SIGNATURE_NAMESPACE
        return AUTHORIZATION_SIGNATURE_NAMESPACE


def build_authorization_seal(payload_without_seal: Mapping[str, Any]) -> str:
    """Compute the canonical self-seal a caller must place under
    ``authorization_sha256`` before writing an authorization file."""

    return sha256_json(
        {
            key: value
            for key, value in payload_without_seal.items()
            if key not in _AUTHORIZATION_OPTIONAL_SIGNATURE_KEYS
        }
    )


def verify_authorization_signature(
    runner: CommandRunner,
    authorization: RunAuthorization,
    *,
    signature_path: Path,
    authorized_signers_path: Path,
) -> None:
    """Verify a detached OpenSSH signature over the authorization payload.

    Reuses this repository's existing safe pattern (``ssh-keygen -Y
    verify``, fed the canonical authorization JSON on stdin, against a
    caller-provided ``authorized_signers`` file) rather than inventing a new
    signature mechanism; both paths are independently required to be
    bounded, non-symlink, regular files first.
    """

    _require_safe_regular_file(signature_path, label="authorization signature")
    _require_safe_regular_file(authorized_signers_path, label="authorized signers")
    message = canonical_json(authorization.to_dict())
    result = runner.run(
        (
            "ssh-keygen",
            "-Y",
            "verify",
            "-f",
            str(authorized_signers_path),
            "-I",
            AUTHORIZATION_SIGNER_IDENTITY,
            "-n",
            authorization.signature_namespace,
            "-s",
            str(signature_path),
        ),
        description="verify_authorization_signature",
        timeout=10,
        input_text=message,
    )
    if not result.ok:
        raise HostOrchestrationError(
            "authorization signature did not verify against authorized_signers"
        )


# ---------------------------------------------------------------------------
# Injectable command execution: this module never calls ``subprocess`` or
# opens a socket directly outside of ``SubprocessCommandRunner`` below, so
# every stage can be driven end to end by a hermetic fake in tests.
# ---------------------------------------------------------------------------

_SAFE_EXECUTION_PATH = "/usr/bin:/bin:/usr/local/bin"
_CREDENTIAL_NAME_FRAGMENTS = (
    "TOKEN",
    "PASSWORD",
    "SECRET",
    "API_KEY",
    "APIKEY",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "COOKIE",
    "AUTH",
)
_FORBIDDEN_ROUTING_VARS = (
    "ALL_PROXY",
    "BASH_ENV",
    "DOCKER_HOST",
    "DOCKER_CONFIG",
    "ENV",
    "GIT_ASKPASS",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "SSH_AUTH_SOCK",
    "SSH_ASKPASS",
    "GIT_SSH_COMMAND",
    "GIT_SSH",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "PIP_CONFIG_FILE",
    "PYTHONHOME",
    "PYTHONPATH",
    "SHELLOPTS",
    "ZDOTDIR",
)


def reject_credential_environment(env: Mapping[str, str]) -> None:
    """Refuse to run if the ambient environment carries credential-shaped or
    command-routing variables that could silently change execution
    semantics or exfiltrate secrets (mirrors the safe pattern already used
    by this repository's local Docker orchestrator)."""

    offending: list[str] = []
    for name, value in env.items():
        if not value:
            continue
        upper = name.upper()
        if any(fragment in upper for fragment in _CREDENTIAL_NAME_FRAGMENTS):
            offending.append(name)
        elif upper in _FORBIDDEN_ROUTING_VARS:
            offending.append(name)
    if offending:
        raise HostOrchestrationError(
            "refusing to run with credential-shaped or command-routing "
            f"environment variables set: {sorted(set(offending))}; use "
            "run-vllm-kv-truth-clean-env.py through native /usr/bin/env -i "
            "instead of unsetting individual variables"
        )


@dataclass(frozen=True)
class CommandResult:
    """The only view of a completed command this module ever inspects."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    start_failed: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class CommandRunner(Protocol):
    """Executes one argv and returns its result; the sole I/O seam."""

    def run(
        self,
        argv: Sequence[str],
        *,
        description: str,
        timeout: float,
        input_text: str | None = None,
    ) -> CommandResult: ...


class SubprocessCommandRunner:
    """The only concrete :class:`CommandRunner` that actually spawns a
    process. Never uses ``shell=True``; always runs with a fixed, minimal,
    credential-free environment; always enforces the caller's timeout."""

    def __init__(self) -> None:
        reject_credential_environment(os.environ)

    def run(
        self,
        argv: Sequence[str],
        *,
        description: str,
        timeout: float,
        input_text: str | None = None,
    ) -> CommandResult:
        try:
            completed = subprocess.run(  # noqa: S603 - argv is built by this
                # module from validated fields; never shell-interpreted.
                list(argv),
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={"PATH": _SAFE_EXECUTION_PATH, "LANG": "C", "LC_ALL": "C"},
                check=False,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                returncode=-1,
                stdout="",
                stderr="",
                timed_out=True,
            )
        except (OSError, UnicodeError):
            return CommandResult(
                returncode=-1,
                stdout="",
                stderr="",
                start_failed=True,
            )
        return CommandResult(
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )


def _parse_keyscan_output(
    result: CommandResult, *, host: str, port: int
) -> tuple[str, str]:
    if result.timed_out:
        raise HostOrchestrationError("TOFU ssh-keyscan timed out")
    if result.start_failed:
        raise HostOrchestrationError("TOFU ssh-keyscan could not start")
    if result.returncode != 0:
        raise HostOrchestrationError("TOFU ssh-keyscan returned a nonzero status")
    if result.stderr:
        raise HostOrchestrationError("TOFU ssh-keyscan stderr was ambiguous")
    if "\r" in result.stdout or not result.stdout.endswith("\n"):
        raise HostOrchestrationError("TOFU ssh-keyscan output was truncated")
    lines = result.stdout.splitlines()
    key_lines: list[str] = []
    banner_prefixes = (f"# {host}:{port} SSH-", f"# [{host}]:{port} SSH-")
    for line in lines:
        if line.startswith("#"):
            if (
                len(line) > 512
                or any(ord(character) < 32 for character in line)
                or not line.startswith(banner_prefixes)
            ):
                raise HostOrchestrationError(
                    "TOFU ssh-keyscan output contained an ambiguous banner"
                )
        else:
            key_lines.append(line)
    if len(key_lines) != 1:
        raise HostOrchestrationError(
            "TOFU ssh-keyscan must return exactly one host-key line"
        )
    parts = key_lines[0].split()
    if len(parts) != 3:
        raise HostOrchestrationError("TOFU ssh-keyscan output was malformed")
    expected_endpoint = openssh_known_hosts_host_token(host, port)
    if parts[0] != expected_endpoint:
        raise HostOrchestrationError(
            "TOFU ssh-keyscan endpoint does not match the preregistered endpoint"
        )
    if parts[1] != "ssh-ed25519":
        raise HostOrchestrationError(
            "TOFU ssh-keyscan returned an unexpected host-key algorithm"
        )
    key_blob = _decode_ed25519_public_key(parts[2])
    return parts[2], openssh_sha256_fingerprint(key_blob)


def enroll_tofu_host_key(
    request_path: Path,
    runner: CommandRunner,
    *,
    now_fn: NowFn = lambda: datetime.now(UTC),
) -> TofuEnrollmentReceipt:
    """Enroll one unauthenticated ED25519 key for one preregistered IP endpoint."""

    request = TofuEnrollmentRequest.read(request_path)
    flags = os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(request.known_hosts_path, flags)
    except OSError as exc:
        raise HostOrchestrationError(
            f"known_hosts_path could not be opened safely: {exc}"
        ) from exc
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_uid != os.geteuid()
            or stat.S_IMODE(opened.st_mode) != 0o600
            or opened.st_size != 0
        ):
            raise HostOrchestrationError(
                "known_hosts_path must remain a fresh current-user-owned mode-0600 "
                "empty regular file"
            )
        argv = (
            SSH_KEYSCAN_PATH,
            "-T",
            str(SSH_KEYSCAN_CONNECT_TIMEOUT_SECONDS),
            "-t",
            "ed25519",
            "-p",
            str(request.port),
            request.host,
        )
        result = runner.run(
            argv,
            description="enroll_tofu_host_key",
            timeout=SSH_KEYSCAN_PROCESS_TIMEOUT_SECONDS,
        )
        key_base64, fingerprint = _parse_keyscan_output(
            result, host=request.host, port=request.port
        )
        current = request.known_hosts_path.lstat()
        if (
            current.st_dev != opened.st_dev
            or current.st_ino != opened.st_ino
            or current.st_size != 0
        ):
            raise HostOrchestrationError(
                "known_hosts_path changed during TOFU enrollment"
            )
        known_hosts_content = (
            f"{openssh_known_hosts_host_token(request.host, request.port)} "
            f"ssh-ed25519 {key_base64}\n"
        ).encode("ascii")
        os.write(descriptor, known_hosts_content)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)

    known_hosts_sha256 = hashlib.sha256(known_hosts_content).hexdigest()
    observed_at = now_fn().astimezone(UTC)
    unsealed = {
        "schema_version": TOFU_ENROLLMENT_RECEIPT_SCHEMA_VERSION,
        "policy": HostKeyTrustPolicy.TOFU_UNVERIFIED.value,
        "provider_identity_independently_authenticated": False,
        "identity_statement": TOFU_IDENTITY_STATEMENT,
        "endpoint": {"host": request.host, "port": request.port},
        "host_key": {
            "algorithm": "ssh-ed25519",
            "base64": key_base64,
            "fingerprint_sha256": fingerprint,
        },
        "observed_at": _canonical_timestamp(observed_at),
        "tool": {
            "path": SSH_KEYSCAN_PATH,
            "argv": list(argv),
            "environment": SSH_KEYSCAN_ENVIRONMENT,
            "process_timeout_seconds": SSH_KEYSCAN_PROCESS_TIMEOUT_SECONDS,
        },
        "known_hosts": {
            "path": str(request.known_hosts_path),
            "content_sha256": known_hosts_sha256,
        },
    }
    payload = {**unsealed, "receipt_sha256": sha256_json(unsealed)}
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("ascii")
    receipt_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        receipt_flags |= os.O_NOFOLLOW
    try:
        receipt_descriptor = os.open(request.receipt_path, receipt_flags, 0o600)
    except OSError as exc:
        raise HostOrchestrationError(
            f"TOFU enrollment receipt must be a new non-symlink file: {exc}"
        ) from exc
    try:
        os.write(receipt_descriptor, encoded)
        os.fsync(receipt_descriptor)
    finally:
        os.close(receipt_descriptor)
    return TofuEnrollmentReceipt.from_dict(payload)


def checked(
    runner: CommandRunner,
    argv: Sequence[str],
    *,
    description: str,
    timeout: float,
    input_text: str | None = None,
) -> CommandResult:
    """Run ``argv`` and raise a non-leaking error on failure.

    The raised message names only the failed stage's ``description`` --
    never ``argv`` content or ``stderr`` -- so a host path, key fingerprint,
    or any other operator-identifying detail can never reach a log line or
    exception message by accident.
    """

    result = runner.run(
        argv, description=description, timeout=timeout, input_text=input_text
    )
    if not result.ok:
        raise HostOrchestrationError(f"stage failed: {description}")
    return result


_SAFE_REASON_MESSAGES: dict[str, tuple[str, str]] = {
    "operation_timeout": ("timeout", "the operation timed out"),
    "operation_start_failed": ("local_start", "the operation could not start"),
    "preflight_missing_linux": (
        "host_prerequisite",
        "the remote host did not identify as Linux",
    ),
    "preflight_missing_nvidia_smi": (
        "host_prerequisite",
        "the remote host does not provide nvidia-smi",
    ),
    "preflight_missing_docker": (
        "host_prerequisite",
        "the remote host does not provide Docker",
    ),
    "preflight_docker_execution_denied": (
        "host_prerequisite",
        "the preregistered Docker execution mode cannot access the daemon",
    ),
    "preflight_missing_sudo": (
        "host_prerequisite",
        "the remote host does not provide noninteractive sudo",
    ),
    "preflight_missing_python3": (
        "host_prerequisite",
        "the remote host does not provide Python 3",
    ),
    "preflight_probe_failed": (
        "remote_command",
        "the vanilla-host preflight probe failed",
    ),
    "identity_gate_failed": (
        "remote_command",
        "the SSH identity gate failed",
    ),
    "source_transfer_failed": (
        "transfer",
        "the checked source transfer failed",
    ),
    "image_preparation_failed": (
        "container_image",
        "the pinned image preparation or attestation failed",
    ),
    "model_download_interface_missing": (
        "downloader_attestation",
        "the pinned image lacks the authorized downloader interface",
    ),
    "model_download_version_mismatch": (
        "downloader_attestation",
        "the pinned image downloader version does not match authorization",
    ),
    "model_download_failed": (
        "model_acquisition",
        "the in-container model download failed",
    ),
    "model_inventory_mismatch": (
        "model_inventory",
        "the downloaded model inventory does not match the exact manifest",
    ),
    "canary_failed": ("gpu_lane", "the event-bearing canary failed"),
    "pair_lane_failed": ("gpu_lane", "a fixed pair lane failed"),
    "eviction_lane_failed": ("gpu_lane", "the fixed eviction lane failed"),
    "evidence_archive_failed": (
        "evidence_transfer",
        "the remote evidence archive could not be prepared",
    ),
    "evidence_digest_failed": (
        "evidence_transfer",
        "the remote evidence digest could not be computed",
    ),
    "evidence_download_failed": (
        "evidence_transfer",
        "the evidence archive transfer failed",
    ),
    "run_interrupted": (
        "interruption",
        "the coordinator received a termination signal",
    ),
    "teardown_cleanup_failed": (
        "teardown",
        "scoped remote cleanup or key removal failed",
    ),
    "teardown_shutdown_failed": (
        "teardown",
        "the remote shutdown command failed",
    ),
    "teardown_cleanup_and_shutdown_failed": (
        "teardown",
        "scoped remote cleanup or key removal and remote shutdown both failed",
    ),
    "teardown_outcome_unknown": (
        "teardown",
        "the remote teardown ended before cleanup and shutdown were proved",
    ),
}
_SAFE_REASON_MARKER = re.compile(r"^LLMTRACEFX_REASON=([a-z0-9_]{1,80})$")
_MAX_SAFE_FAILURE_MESSAGE_LENGTH = 160


@dataclass(frozen=True)
class OperationReceipt:
    """Private, path-free result for one local or remote operation."""

    stage: str
    substage: str
    command_description: str
    return_code: int
    timed_out: bool
    stderr_category: str
    stderr_message: str
    reason_code: str | None
    reserved_minutes: int
    docker_execution_mode: DockerExecutionMode
    docker_execution_config_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "2",
            "stage": self.stage,
            "substage": self.substage,
            "command_description": self.command_description,
            "return_code": self.return_code,
            "timed_out": self.timed_out,
            "stderr_category": self.stderr_category,
            "stderr_message": self.stderr_message,
            "reason_code": self.reason_code,
            "reserved_minutes": self.reserved_minutes,
            "docker_execution_mode": self.docker_execution_mode.value,
            "docker_execution_config_sha256": self.docker_execution_config_sha256,
        }


def _safe_failure(result: CommandResult, default_reason: str) -> tuple[str, str, str]:
    if result.timed_out:
        reason = "operation_timeout"
    elif result.start_failed:
        reason = "operation_start_failed"
    else:
        reason = default_reason
        marked_reasons: list[str] = []
        for line in result.stderr.splitlines():
            match = _SAFE_REASON_MARKER.fullmatch(line.strip())
            if match is not None and match.group(1) in _SAFE_REASON_MESSAGES:
                marked_reasons.append(match.group(1))
        if marked_reasons:
            reason = marked_reasons[-1]
    category, message = _SAFE_REASON_MESSAGES[reason]
    return reason, category, message[:_MAX_SAFE_FAILURE_MESSAGE_LENGTH]


# ---------------------------------------------------------------------------
# Strict, key-only SSH/SCP option set shared by every remote command this
# module builds. No forwarding, no control sockets, no agent, no password or
# keyboard-interactive fallback, ever.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrictSSHOptions:
    config: ProtectedExecutionConfig

    def shared_options(self) -> tuple[str, ...]:
        return (
            "-F",
            "/dev/null",
            "-o",
            "BatchMode=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "PasswordAuthentication=no",
            "-o",
            "KbdInteractiveAuthentication=no",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            f"UserKnownHostsFile={self.config.known_hosts_path}",
            "-o",
            "GlobalKnownHostsFile=/dev/null",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ForwardX11=no",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "ProxyCommand=none",
            "-o",
            "ProxyJump=none",
            "-o",
            "PermitLocalCommand=no",
            "-o",
            "KnownHostsCommand=none",
            "-o",
            "IdentityAgent=none",
            "-o",
            "PKCS11Provider=none",
            "-o",
            "ControlMaster=no",
            "-o",
            "ControlPath=none",
            "-i",
            str(self.config.private_key_path),
        )

    def ssh_command(self, remote_command: str) -> tuple[str, ...]:
        return (
            "ssh",
            "-p",
            str(self.config.port),
            *self.shared_options(),
            f"{self.config.user}@{self.config.host}",
            remote_command,
        )

    def scp_upload_command(self, local_path: Path, remote_path: str) -> tuple[str, ...]:
        return (
            "scp",
            "-P",
            str(self.config.port),
            *self.shared_options(),
            str(local_path),
            f"{self.config.user}@{self.config.host}:{remote_path}",
        )

    def scp_download_command(
        self, remote_path: str, local_path: Path
    ) -> tuple[str, ...]:
        return (
            "scp",
            "-P",
            str(self.config.port),
            *self.shared_options(),
            f"{self.config.user}@{self.config.host}:{remote_path}",
            str(local_path),
        )

    def public_record(self) -> dict[str, Any]:
        """Publication-safe: only the fixed option *names*, never values
        that could identify the host/user/key/known-hosts path."""

        record = {
            "batch_mode": True,
            "identities_only": True,
            "password_authentication": False,
            "keyboard_interactive_authentication": False,
            "strict_host_key_checking": True,
            "forward_agent": False,
            "forward_x11": False,
            "control_master": False,
            "control_path": "none",
        }
        if self.config.host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED:
            record.update(
                {
                    "host_key_trust_policy": (HostKeyTrustPolicy.TOFU_UNVERIFIED.value),
                    "provider_identity_independently_authenticated": False,
                    "enrollment_mitm_resistance_supported": False,
                    "secure_provider_provenance_supported": False,
                    "independent_host_key_verification_supported": False,
                    "tofu_enrollment_receipt_sha256": (
                        self.config.tofu_enrollment_receipt_sha256
                    ),
                }
            )
        return record


# ---------------------------------------------------------------------------
# Fixed AB-pair ordering and Docker labeling.
# ---------------------------------------------------------------------------

#: The plan's fixed four fresh pairs, in order. Each entry is the lane order
#: within that pair's two fresh container invocations.
AB_PAIR_ORDER: tuple[tuple[str, str], ...] = (
    ("A", "B"),
    ("B", "A"),
    ("B", "A"),
    ("A", "B"),
)

RUN_LABEL_PREFIX = "llmtracefx.kv_truth.run"

#: Cache-salt support remains false until the exact pinned runtime surface is
#: positively exercised. Per the plan ("salt only if exact surface supports
#: it"), the conservative result is ``unsupported``, never a fabricated pass.
CACHE_SALT_SUPPORT_CONFIRMED = False


def ab_pair_lane_tags() -> tuple[str, ...]:
    """The eight fixed ``pair{N}-slot{M}-{lane}`` output tags, in the exact
    order :meth:`RemoteOrchestrator.stage_four_ab_pairs` invokes them."""

    tags = []
    for pair_index, order in enumerate(AB_PAIR_ORDER, start=1):
        for slot, lane in enumerate(order, start=1):
            tags.append(f"pair{pair_index}-slot{slot}-{lane.lower()}")
    return tuple(tags)


def b_lane_output_tags() -> tuple[str, ...]:
    """The four fixed cache-enabled ("B") lane output tags among the eight
    AB-pair invocations -- the only ones eligible for cache-reuse claims."""

    return tuple(tag for tag in ab_pair_lane_tags() if tag.endswith("-b"))


def docker_run_label(nonce: str) -> str:
    return f"{RUN_LABEL_PREFIX}={nonce}"


def _quote(value: str) -> str:
    """Defensive remote-shell quoting; used even for already-validated
    values so a future refactor cannot silently reintroduce injection."""

    return shlex.quote(value)


@dataclass(frozen=True)
class DockerCommand:
    """Render every Docker invocation from one preregistered execution mode."""

    mode: DockerExecutionMode

    @property
    def prefix(self) -> tuple[str, ...]:
        if self.mode is DockerExecutionMode.DIRECT:
            return ("docker",)
        if self.mode is DockerExecutionMode.SUDO_NONINTERACTIVE:
            return ("sudo", "-n", "--", "docker")
        raise HostOrchestrationError("unsupported Docker execution mode")

    def argv(self, *arguments: str) -> tuple[str, ...]:
        return (*self.prefix, *arguments)

    def shell(self, *arguments: str) -> str:
        return " ".join(_quote(part) for part in self.argv(*arguments))

    def xargs_shell(self, *arguments: str) -> str:
        return " ".join(
            ("xargs", "-r", *(_quote(part) for part in self.argv(*arguments)))
        )


@dataclass(frozen=True)
class RunPaths:
    """The one fixed remote directory layout this protocol ever uses."""

    remote_workspace: str

    @property
    def repo_dir(self) -> str:
        return f"{self.remote_workspace}/repo"

    @property
    def model_dir(self) -> str:
        return f"{self.remote_workspace}/model"

    @property
    def evidence_dir(self) -> str:
        return f"{self.remote_workspace}/evidence"

    @property
    def receipts_dir(self) -> str:
        return f"{self.remote_workspace}/receipts"

    @property
    def hf_scratch_dir(self) -> str:
        return f"{self.remote_workspace}/hf-scratch"

    @property
    def source_archive_remote_path(self) -> str:
        return f"{self.remote_workspace}/source.tar"


_COMMIT_HEAD_MEMBER = "COMMIT_HEAD"
_RUNNER_SOURCE_MEMBER = "llmtracefx/vllm_kv_truth/runner.py"


def _validate_safe_tar_member(member: tarfile.TarInfo) -> None:
    """Reject any tar member that is unsafe to trust: absolute paths, ``..``
    traversal, or anything other than a plain regular file or directory
    (no symlinks, hardlinks, devices, or fifos)."""

    name = member.name
    if name.startswith("/") or name.startswith("..") or ".." in name.split("/"):
        raise HostOrchestrationError(
            f"archive contains an unsafe member path: {name!r}"
        )
    if not (member.isfile() or member.isdir()):
        raise HostOrchestrationError(
            f"archive contains a non-regular member (symlink/device/etc.): {name!r}"
        )


def read_runner_archive_commit_marker(archive_path: Path) -> tuple[bytes, str]:
    """Read a checked source archive's bytes and its embedded exact commit.

    The archive is expected to be a deterministic tarball of this
    repository's tree at the *future* merged commit, containing exactly one
    top-level plain-text member named ``COMMIT_HEAD`` whose stripped
    contents are the 40-hex commit the archive was produced from. This lets
    the orchestrator verify "archive hash/HEAD" purely locally, with no
    network access and no live ``git fetch`` against any remote -- the
    archive is staged once, out of band, by whoever prepares the run.

    Every tar member is validated as a safe, bounded, regular file (no
    absolute paths, no ``..`` traversal, no symlinks/hardlinks/devices)
    before any bytes are trusted.
    """

    archive_bytes = read_bounded_regular_bytes(archive_path, MAX_SOURCE_ARCHIVE_BYTES)
    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as tar:
            marker_member = None
            for member in tar.getmembers():
                _validate_safe_tar_member(member)
                name = member.name
                if name in (_COMMIT_HEAD_MEMBER, f"./{_COMMIT_HEAD_MEMBER}"):
                    marker_member = member
            if marker_member is None:
                raise HostOrchestrationError(
                    "checked source archive does not contain a COMMIT_HEAD marker"
                )
            extracted = tar.extractfile(marker_member)
            if extracted is None:
                raise HostOrchestrationError(
                    "checked source archive's COMMIT_HEAD marker is not a "
                    "readable regular file"
                )
            commit = extracted.read().decode("ascii", errors="strict").strip()
    except tarfile.TarError as exc:
        raise HostOrchestrationError(
            f"checked source archive is not a valid tar archive: {exc}"
        ) from exc
    commit = _require_pattern(commit, _COMMIT_HEX, field_name="archive COMMIT_HEAD")
    return archive_bytes, commit


def runner_source_digest_from_archive(archive_bytes: bytes) -> str:
    """Hash the exact runner source member carried by the authorized archive."""

    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as tar:
            matches = [
                member
                for member in tar.getmembers()
                if member.name in {_RUNNER_SOURCE_MEMBER, f"./{_RUNNER_SOURCE_MEMBER}"}
            ]
            if len(matches) != 1 or not matches[0].isfile():
                raise HostOrchestrationError(
                    "checked source archive must contain exactly one regular "
                    "kv_truth_runner.py member"
                )
            extracted = tar.extractfile(matches[0])
            if extracted is None:
                raise HostOrchestrationError(
                    "checked source archive runner member is unreadable"
                )
            return "sha256:" + hashlib.sha256(extracted.read()).hexdigest()
    except tarfile.TarError as exc:
        raise HostOrchestrationError(
            f"checked source archive is not a valid tar archive: {exc}"
        ) from exc


def _expected_runtime_model_digests() -> tuple[str, str]:
    manifest = json.loads(
        read_bounded_regular_text(
            MODEL_CONVERSION_MANIFEST_PATH, MAX_MANIFEST_ARTIFACT_BYTES
        )
    )
    files = sorted(manifest["source"]["files"], key=lambda item: item["path"])
    tokenizer_files = [
        item for item in files if "tokenizer" in str(item["path"]).lower()
    ]
    return (
        "sha256:" + sha256_json(files),
        "sha256:" + sha256_json(tokenizer_files),
    )


def extract_safe_tar(archive_bytes: bytes, destination: Path) -> None:
    """Safely extract a bounded tar archive of evidence into ``destination``.

    Every member is validated the same way as
    :func:`read_runner_archive_commit_marker` (no absolute paths, no ``..``
    traversal, no symlinks/hardlinks/devices) *before* any bytes are
    written, and files are written individually (never via
    ``TarFile.extractall``) so this behaves identically across Python
    versions regardless of their default extraction-filter policy.
    """

    if len(archive_bytes) > MAX_SOURCE_ARCHIVE_BYTES:
        raise HostOrchestrationError(
            "evidence archive exceeds the maximum trusted archive size"
        )
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as tar:
            members = tar.getmembers()
            for member in members:
                _validate_safe_tar_member(member)
            for member in members:
                target = destination / member.name
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(extracted.read())
    except tarfile.TarError as exc:
        raise HostOrchestrationError(
            f"evidence archive is not a valid tar archive: {exc}"
        ) from exc


def build_model_inventory_verification_script(paths: RunPaths) -> str:
    """A remote POSIX-shell script verifying the staged model tree against
    the committed 15-file/16,397,461,266-byte SHA-256 inventory.

    Reads the manifest from *this* (local, already-committed) file so the
    remote host is verified against the exact same inventory the offline
    live adapter/runner already trust -- never a separate, driftable copy.
    """

    manifest_text = read_bounded_regular_text(
        MODEL_CONVERSION_MANIFEST_PATH, MAX_MANIFEST_ARTIFACT_BYTES
    )
    manifest = json.loads(manifest_text)
    files = manifest["source"]["files"]
    if len(files) != EXPECTED_MODEL_FILE_COUNT:
        raise HostOrchestrationError(
            "committed model manifest file count no longer matches the "
            "pinned protocol expectation"
        )
    total_bytes = sum(int(entry["size_bytes"]) for entry in files)
    if total_bytes != EXPECTED_MODEL_BYTES:
        raise HostOrchestrationError(
            "committed model manifest total bytes no longer match the "
            "pinned protocol expectation"
        )
    lines = ["set -eu", f"cd {_quote(paths.model_dir)}"]
    expected_paths = "\n".join(sorted(str(entry["path"]) for entry in files))
    lines.extend(
        [
            "ACTUAL_FILES=$(find . -type f -printf '%P\\n' | LC_ALL=C sort)",
            "EXPECTED_FILES=$(cat <<'LLMTRACEFX_EXPECTED_MODEL_FILES'",
            expected_paths,
            "LLMTRACEFX_EXPECTED_MODEL_FILES",
            ")",
            'test "$ACTUAL_FILES" = "$EXPECTED_FILES"',
        ]
    )
    for entry in files:
        rel_path = str(entry["path"])
        if rel_path.startswith("/") or ".." in rel_path.split("/"):
            raise HostOrchestrationError(
                f"committed model manifest path is unsafe: {rel_path!r}"
            )
        expected_hash = _require_pattern(
            entry["sha256"], _SHA256_HEX, field_name="manifest file sha256"
        )
        expected_size = int(entry["size_bytes"])
        quoted_path = _quote(rel_path)
        lines.append(f'test "$(wc -c < {quoted_path})" = "{expected_size}"')
        lines.append(f'echo "{expected_hash}  {rel_path}" | sha256sum -c -')
    lines.append(f"echo TOTAL_BYTES={total_bytes}")
    lines.append(f"echo TOTAL_FILES={len(files)}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class LaneInvocation:
    """One fully-formed lane container invocation, ready to execute."""

    lane: str
    output_relative_path: str
    container_name: str


def build_docker_run_argv(
    *,
    docker: DockerCommand,
    authorization: RunAuthorization,
    paths: RunPaths,
    invocation: LaneInvocation,
    derived_image_id: str,
) -> tuple[str, ...]:
    """The one real ``docker run`` command every lane invocation uses.

    Always ``--network none``, always the fixed offline environment, always
    labeled with this run's nonce so teardown can find (and only find)
    this run's containers.
    """

    env_pairs: list[str] = []
    for key, value in sorted(REQUIRED_ENVIRONMENT_VARIABLES.items()):
        env_pairs.extend(("-e", f"{key}={value}"))
    expected_identity_env = {
        "EXPECTED_REPOSITORY_COMMIT": authorization.repository_head,
        "EXPECTED_VLLM_SOURCE_COMMIT": VLLM_SOURCE_COMMIT,
        "EXPECTED_IMAGE_ID": _require_pattern(
            derived_image_id, _SHA256_REF, field_name="derived_image_id"
        ),
        "EXPECTED_EXPERIMENT_NONCE": authorization.nonce,
        "EXPECTED_MODEL_REVISION": MODEL_REVISION,
        "EXPECTED_GPU_NAME": EXPECTED_GPU_NAME,
        "EXPECTED_GPU_DRIVER": EXPECTED_DRIVER,
        "EXPECTED_GPU_MEMORY_MIB": str(EXPECTED_MEMORY_MIB),
    }
    for key, value in sorted(expected_identity_env.items()):
        env_pairs.extend(("-e", f"{key}={value}"))

    return docker.argv(
        "run",
        "--rm",
        "--network",
        "none",
        "--gpus",
        f"count={authorization.gpu_expected_count}",
        "--label",
        docker_run_label(authorization.nonce),
        "--name",
        invocation.container_name,
        *env_pairs,
        "-v",
        f"{paths.model_dir}:/model:ro",
        "-v",
        f"{paths.evidence_dir}:/evidence",
        derived_image_id,
        "python3",
        "-m",
        "llmtracefx.vllm_kv_truth.runner",
        "--lane",
        invocation.lane,
        "--model-path",
        "/model",
        "--attestation",
        "/evidence/identity-receipt.json",
        "--output",
        f"/evidence/{invocation.output_relative_path}",
    )


def build_model_download_argv(
    *,
    docker: DockerCommand,
    authorization: RunAuthorization,
    paths: RunPaths,
    derived_image_id: str,
) -> tuple[str, ...]:
    """Build the only network-enabled container command in the protocol."""

    return docker.argv(
        "run",
        "--rm",
        "--network",
        "bridge",
        "--label",
        docker_run_label(authorization.nonce),
        "--name",
        container_name(authorization.nonce, "model-download"),
        "-e",
        "HF_HOME=/hf",
        "-e",
        "HF_HUB_DISABLE_TELEMETRY=1",
        "-v",
        f"{paths.model_dir}:/model",
        "-v",
        f"{paths.hf_scratch_dir}:/hf",
        _require_pattern(derived_image_id, _SHA256_REF, field_name="derived_image_id"),
        "python3",
        "-m",
        "llmtracefx.vllm_kv_truth.model_download",
        "download",
        "--destination",
        "/model",
        "--scratch",
        "/hf",
    )


def container_name(nonce: str, tag: str) -> str:
    return _require_label(f"kv-truth-{nonce}-{tag}"[:128], field_name="container_name")


class OrchestratorState(str, Enum):  # noqa: UP042 - StrEnum changes str()
    """The one-attempt run's coarse-grained state machine states."""

    PENDING = "pending"
    PREFLIGHT = "preflight"
    IDENTITY_GATE = "identity_gate"
    IMAGE_PREPARATION = "image_preparation"
    MODEL_ACQUISITION = "model_acquisition"
    CANARY = "canary"
    AB_PAIRS = "ab_pairs"
    EVICTION_LANE = "eviction_lane"
    EVIDENCE_EXPORT = "evidence_export"
    TEARDOWN = "teardown"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class StageOutcome:
    stage: str
    ok: bool
    detail: str = ""


NowFn = Callable[[], datetime]


class RemoteOrchestrator:
    """Drives the fixed one-attempt remote protocol for one authorized run.

    Every method below builds a real, complete argv (ssh/scp/docker) and
    executes it only through the injected :class:`CommandRunner` -- nothing
    here opens a socket or spawns ``ssh``/``docker`` directly, which is what
    lets this module's own tests exercise the *entire* stage/state machine
    with a hermetic fake and assert zero SSH/network/GPU activity ever
    actually occurs during ``pytest``.
    """

    def __init__(
        self,
        *,
        config: ProtectedExecutionConfig,
        authorization: RunAuthorization,
        runner: CommandRunner,
        now_fn: NowFn = lambda: datetime.now(UTC),
    ) -> None:
        self.config = config
        self.authorization = authorization
        self.runner = runner
        self.now_fn = now_fn
        if config.host_key_trust_policy is not authorization.host_key_trust_policy:
            raise HostOrchestrationError(
                "protected config host-key trust policy does not match authorization"
            )
        if config.host_key_trust_policy is HostKeyTrustPolicy.TOFU_UNVERIFIED:
            assert config.host_key_ed25519_base64 is not None
            expected_key_sha256 = hashlib.sha256(
                _decode_ed25519_public_key(config.host_key_ed25519_base64)
            ).hexdigest()
            mismatches = []
            if expected_key_sha256 != authorization.host_key_ed25519_sha256:
                mismatches.append("ED25519 key")
            if (
                config.host_key_fingerprint_sha256
                != authorization.host_key_fingerprint_sha256
            ):
                mismatches.append("fingerprint")
            if config.known_hosts_sha256 != authorization.known_hosts_sha256:
                mismatches.append("known_hosts digest")
            if (
                config.tofu_enrollment_receipt_sha256
                != authorization.tofu_enrollment_receipt_sha256
            ):
                mismatches.append("TOFU enrollment receipt digest")
            if (
                config.host_key_trust_binding_sha256()
                != authorization.host_key_trust_binding_sha256
            ):
                mismatches.append("host-key trust binding")
            if mismatches:
                raise HostOrchestrationError(
                    "protected config TOFU bindings do not match authorization: "
                    + ", ".join(mismatches)
                )
        if config.docker_execution_mode is not authorization.docker_execution_mode:
            raise HostOrchestrationError(
                "protected config Docker execution mode does not match authorization"
            )
        config_docker_execution_digest = docker_execution_config_sha256(
            config.docker_execution_mode
        )
        if (
            config_docker_execution_digest
            != authorization.docker_execution_config_sha256
        ):
            raise HostOrchestrationError(
                "protected config Docker execution hash does not match authorization"
            )
        self.ssh_options = StrictSSHOptions(config)
        self._docker = DockerCommand(config.docker_execution_mode)
        self.paths = RunPaths(config.remote_workspace)
        self.state = OrchestratorState.PENDING
        self.outcomes: list[StageOutcome] = []
        self.derived_image_id: str | None = None
        self.expected_runner_source_digest: str | None = None
        self.downloader_attestation: dict[str, str] | None = None
        self.operation_receipts: list[OperationReceipt] = []

    @property
    def operation_receipt_path(self) -> Path:
        return self.config.local_evidence_dir / "private-operation-receipts.jsonl"

    @property
    def docker(self) -> DockerCommand:
        """The immutable Docker policy validated against sealed authorization."""

        return self._docker

    def _persist_operation_receipts(self) -> None:
        directory = self.config.local_evidence_dir
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink():
            raise HostOrchestrationError(
                "local evidence directory must not be a symlink"
            )
        text = "".join(
            canonical_json(receipt.to_dict()) + "\n"
            for receipt in self.operation_receipts
        )
        temporary = directory / f".operation-receipts.{os.getpid()}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(temporary, flags, 0o600)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.operation_receipt_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _checked(
        self,
        argv: Sequence[str],
        *,
        stage: str,
        substage: str,
        description: str,
        timeout: float,
        default_reason: str,
        reserve_stage: str | None,
        input_text: str | None = None,
    ) -> CommandResult:
        reserved_minutes = (
            CLEANUP_RESERVE_MINUTES
            if reserve_stage is None
            else remaining_reserve_minutes(stage_index(reserve_stage))
        )
        try:
            result = self.runner.run(
                argv,
                description=description,
                timeout=timeout,
                input_text=input_text,
            )
        except HostOrchestrationError as exc:
            if exc.reason_code == "run_interrupted":
                raise
            result = CommandResult(
                returncode=-1,
                stdout="",
                stderr="",
                timed_out="timed out" in str(exc).lower(),
                start_failed="timed out" not in str(exc).lower(),
            )
        if result.ok:
            receipt = OperationReceipt(
                stage=stage,
                substage=substage,
                command_description=description,
                return_code=result.returncode,
                timed_out=False,
                stderr_category="none",
                stderr_message="",
                reason_code=None,
                reserved_minutes=reserved_minutes,
                docker_execution_mode=self.config.docker_execution_mode,
                docker_execution_config_sha256=(
                    self.authorization.docker_execution_config_sha256
                ),
            )
        else:
            reason, category, message = _safe_failure(result, default_reason)
            receipt = OperationReceipt(
                stage=stage,
                substage=substage,
                command_description=description,
                return_code=result.returncode,
                timed_out=result.timed_out,
                stderr_category=category,
                stderr_message=message,
                reason_code=reason,
                reserved_minutes=reserved_minutes,
                docker_execution_mode=self.config.docker_execution_mode,
                docker_execution_config_sha256=(
                    self.authorization.docker_execution_config_sha256
                ),
            )
        self.operation_receipts.append(receipt)
        self._persist_operation_receipts()
        if not result.ok:
            raise HostOrchestrationError(
                receipt.stderr_message,
                stage=stage,
                substage=substage,
                reason_code=receipt.reason_code,
            )
        return result

    def _local_failure(
        self,
        *,
        stage: str,
        substage: str,
        description: str,
        reason_code: str,
        reserve_stage: str | None,
    ) -> NoReturn:
        category, message = _SAFE_REASON_MESSAGES[reason_code]
        reserved_minutes = (
            CLEANUP_RESERVE_MINUTES
            if reserve_stage is None
            else remaining_reserve_minutes(stage_index(reserve_stage))
        )
        self.operation_receipts.append(
            OperationReceipt(
                stage=stage,
                substage=substage,
                command_description=description,
                return_code=-1,
                timed_out=False,
                stderr_category=category,
                stderr_message=message,
                reason_code=reason_code,
                reserved_minutes=reserved_minutes,
                docker_execution_mode=self.config.docker_execution_mode,
                docker_execution_config_sha256=(
                    self.authorization.docker_execution_config_sha256
                ),
            )
        )
        self._persist_operation_receipts()
        raise HostOrchestrationError(
            message,
            stage=stage,
            substage=substage,
            reason_code=reason_code,
        )

    def _require_derived_image_id(self) -> str:
        if self.derived_image_id is None:
            raise HostOrchestrationError(
                "derived image has not passed preparation and inspection"
            )
        return self.derived_image_id

    # -- budget gate ------------------------------------------------------

    def _require_budget(self, stage_name: str) -> None:
        now = self.now_fn()
        if not self.authorization.is_within_validity_window(now):
            raise HostOrchestrationError(
                "authorization is not within its validity window"
            )
        index = stage_index(stage_name)
        if not self.authorization.cutoffs.stage_budget_ok(now, index):
            raise HostOrchestrationError(
                f"refusing to start {stage_name!r}: insufficient reserve for "
                "every remaining mandatory stage before the teardown cutoff"
            )

    def _record(self, stage: str, ok: bool, detail: str = "") -> None:
        self.outcomes.append(StageOutcome(stage=stage, ok=ok, detail=detail))

    def _ledger_entry(self, note: str) -> evidence.ListRateLedgerEntry:
        elapsed_seconds = Decimal(
            str(
                max(
                    (
                        self.now_fn() - self.authorization.billing_started_at
                    ).total_seconds(),
                    0,
                )
            )
        )
        elapsed_minutes = elapsed_seconds / Decimal(60)
        return evidence.ListRateLedgerEntry(
            elapsed_minutes=format(elapsed_minutes.quantize(Decimal("0.000001")), "f"),
            cost_usd=_money_str(
                list_rate_cost_usd(
                    elapsed_minutes, self.authorization.rate_usd_per_hour
                )
            ),
            note=note,
        )

    # -- stage 1: read-only preflight --------------------------------------

    def stage_preflight(self) -> StageOutcome:
        self._require_budget("existing_preflight_planning_reserve")
        self.state = OrchestratorState.PREFLIGHT
        docker_ps = self.docker.shell("ps", "-aq")
        docker_info = self.docker.shell("info")
        docker_version = self.docker.shell("version", "--format", "{{.Server.Version}}")
        docker_failure = (
            "{ echo LLMTRACEFX_REASON=preflight_docker_execution_denied >&2; exit 1; }"
        )
        script = "\n".join(
            [
                "set -eu",
                (
                    "command -v uname >/dev/null 2>&1 || "
                    "{ echo LLMTRACEFX_REASON=preflight_missing_linux >&2; exit 1; }"
                ),
                (
                    'test "$(uname -s)" = Linux || '
                    "{ echo LLMTRACEFX_REASON=preflight_missing_linux >&2; exit 1; }"
                ),
                (
                    "command -v nvidia-smi >/dev/null 2>&1 || "
                    "{ echo LLMTRACEFX_REASON=preflight_missing_nvidia_smi >&2; exit 1; }"
                ),
                (
                    "command -v docker >/dev/null 2>&1 || "
                    "{ echo LLMTRACEFX_REASON=preflight_missing_docker >&2; exit 1; }"
                ),
                (
                    "command -v sudo >/dev/null 2>&1 || "
                    "{ echo LLMTRACEFX_REASON=preflight_missing_sudo >&2; exit 1; }"
                ),
                (
                    "command -v python3 >/dev/null 2>&1 || "
                    "{ echo LLMTRACEFX_REASON=preflight_missing_python3 >&2; exit 1; }"
                ),
                (
                    "for tool in date uptime df free awk sed wc; do "
                    'command -v "$tool" >/dev/null 2>&1 || '
                    "{ echo LLMTRACEFX_REASON=preflight_probe_failed >&2; exit 1; }; "
                    "done"
                ),
                'echo "OS_NAME=$(uname -s)"',
                'echo "NOW_EPOCH=$(date -u +%s)"',
                'echo "BOOT_EPOCH=$(date -u -d "$(uptime -s)" +%s)"',
                'echo "GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)"',
                (
                    "nvidia-smi --query-gpu=name,driver_version,memory.total,"
                    "compute_cap --format=csv,noheader,nounits | "
                    "sed 's/^/GPU=/'"
                ),
                (
                    "GPU_PROCESS_IDS=$(nvidia-smi "
                    "--query-compute-apps=pid --format=csv,noheader 2>/dev/null) || "
                    "{ echo LLMTRACEFX_REASON=preflight_probe_failed >&2; exit 1; }"
                ),
                (
                    'echo "GPU_PROCESS_COUNT=$(printf \'%s\\n\' "$GPU_PROCESS_IDS" | '
                    'sed "/^[[:space:]]*$/d" | wc -l)"'
                ),
                f'echo "DOCKER_EXECUTION_MODE={self.docker.mode.value}"',
                "echo DOCKER_EXECUTION_CONFIG_SHA256="
                + self.authorization.docker_execution_config_sha256,
                f"CONTAINER_IDS=$({docker_ps}) || {docker_failure}",
                (
                    'echo "CONTAINER_COUNT=$(printf \'%s\\n\' "$CONTAINER_IDS" | '
                    'sed "/^[[:space:]]*$/d" | wc -l)"'
                ),
                f"{docker_info} >/dev/null || {docker_failure}",
                "sudo -n true",
                'echo "SUDO_NONINTERACTIVE=1"',
                'echo "DISK_FREE_BYTES=$(df -PB1 "$HOME" | awk \'NR==2 {print $4}\')"',
                "echo \"RAM_BYTES=$(free -b | awk '/^Mem:/ {print $2}')\"",
                "echo \"SWAP_USED_BYTES=$(free -b | awk '/^Swap:/ {print $3}')\"",
                (
                    'echo "PYTHON_VERSION=$(python3 -c '
                    "'import platform; print(platform.python_version())'"
                    ')"'
                ),
                f"DOCKER_VERSION=$({docker_version}) || {docker_failure}",
                'echo "DOCKER_VERSION=$DOCKER_VERSION"',
            ]
        )
        result = self._checked(
            self.ssh_options.ssh_command("bash -s"),
            stage="preflight",
            substage="host_probe",
            description="stage_preflight",
            timeout=60,
            default_reason="preflight_probe_failed",
            reserve_stage="existing_preflight_planning_reserve",
            input_text=script,
        )
        try:
            self._verify_preflight_output(result.stdout)
        except (HostOrchestrationError, ValueError):
            self._local_failure(
                stage="preflight",
                substage="validate_markers",
                description="stage_preflight_validate",
                reason_code="preflight_probe_failed",
                reserve_stage="existing_preflight_planning_reserve",
            )
        self._record("preflight", True)
        return self.outcomes[-1]

    def _verify_preflight_output(self, stdout: str) -> None:
        markers: dict[str, str] = {}
        for line in stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                markers[key.strip()] = value.strip()
        required = {
            "NOW_EPOCH",
            "OS_NAME",
            "BOOT_EPOCH",
            "GPU_COUNT",
            "GPU",
            "GPU_PROCESS_COUNT",
            "DOCKER_EXECUTION_MODE",
            "DOCKER_EXECUTION_CONFIG_SHA256",
            "CONTAINER_COUNT",
            "SUDO_NONINTERACTIVE",
            "DISK_FREE_BYTES",
            "RAM_BYTES",
            "SWAP_USED_BYTES",
            "PYTHON_VERSION",
            "DOCKER_VERSION",
        }
        if set(markers) != required:
            raise HostOrchestrationError(
                "preflight output markers differ from the exact required set"
            )
        if markers["OS_NAME"] != "Linux":
            raise HostOrchestrationError("preflight host operating system is not Linux")
        if markers["DOCKER_EXECUTION_MODE"] != self.docker.mode.value:
            raise HostOrchestrationError(
                "preflight Docker execution mode does not match authorization"
            )
        if (
            markers["DOCKER_EXECUTION_CONFIG_SHA256"]
            != self.authorization.docker_execution_config_sha256
        ):
            raise HostOrchestrationError(
                "preflight Docker execution hash does not match authorization"
            )
        parts = [part.strip() for part in markers["GPU"].split(",")]
        if len(parts) != 4:
            raise HostOrchestrationError("preflight GPU inventory line is malformed")
        name, driver, memory_str, compute_capability = parts
        if int(markers["GPU_COUNT"]) != self.authorization.gpu_expected_count:
            raise HostOrchestrationError(
                "preflight GPU count does not match authorization"
            )
        if name != EXPECTED_GPU_NAME:
            raise HostOrchestrationError(
                "preflight GPU name does not match protocol pin"
            )
        if driver != EXPECTED_DRIVER:
            raise HostOrchestrationError(
                "preflight GPU driver does not match protocol pin"
            )
        memory_mib = int(memory_str)
        if memory_mib != EXPECTED_MEMORY_MIB:
            raise HostOrchestrationError(
                "preflight GPU memory does not match protocol pin"
            )
        if compute_capability != EXPECTED_GPU_COMPUTE_CAPABILITY:
            raise HostOrchestrationError(
                "preflight GPU compute capability does not match protocol pin"
            )
        if int(markers["GPU_PROCESS_COUNT"]) != 0:
            raise HostOrchestrationError("preflight found an existing GPU process")
        if int(markers["CONTAINER_COUNT"]) != 0:
            raise HostOrchestrationError("preflight found an existing container")
        if int(markers["SWAP_USED_BYTES"]) != 0:
            raise HostOrchestrationError("preflight found swap in use")
        if int(markers["RAM_BYTES"]) < MINIMUM_HOST_RAM_BYTES:
            raise HostOrchestrationError("preflight host RAM is below the minimum")
        if int(markers["DISK_FREE_BYTES"]) < MINIMUM_DISK_FREE_BYTES:
            raise HostOrchestrationError(
                "preflight disk free space is below the minimum"
            )
        if markers["SUDO_NONINTERACTIVE"] != "1":
            raise HostOrchestrationError("preflight sudo is not noninteractive")
        if not markers["PYTHON_VERSION"].startswith("3.12."):
            raise HostOrchestrationError("preflight Python version is not 3.12.x")
        if not markers["DOCKER_VERSION"]:
            raise HostOrchestrationError("preflight Docker version is empty")
        now = datetime.fromtimestamp(int(markers["NOW_EPOCH"]), tz=UTC)
        boot = datetime.fromtimestamp(int(markers["BOOT_EPOCH"]), tz=UTC)
        if abs((boot - self.authorization.billing_started_at).total_seconds()) > 2:
            raise HostOrchestrationError(
                "preflight boot time does not match authorization"
            )
        if abs((now - self.now_fn()).total_seconds()) > 120:
            raise HostOrchestrationError(
                "preflight remote clock differs from the coordinator clock"
            )

    # -- stage 2: approval handoff / identity and source transfer -----------

    def stage_identity_gate(self) -> StageOutcome:
        reserve_stage = "approval_handoff_ssh_identity_source_transfer"
        self._require_budget(reserve_stage)
        self.state = OrchestratorState.IDENTITY_GATE
        try:
            archive_bytes, archive_commit = read_runner_archive_commit_marker(
                self.config.local_runner_archive
            )
        except HostOrchestrationError:
            self._local_failure(
                stage="identity_source_transfer",
                substage="validate_source_archive",
                description="stage_identity_source_validate",
                reason_code="source_transfer_failed",
                reserve_stage=reserve_stage,
            )
        if archive_commit != self.authorization.repository_head:
            self._local_failure(
                stage="identity_source_transfer",
                substage="validate_source_archive",
                description="stage_identity_source_validate",
                reason_code="source_transfer_failed",
                reserve_stage=reserve_stage,
            )
        local_archive_digest = hashlib.sha256(archive_bytes).hexdigest()
        if (
            f"sha256:{local_archive_digest}"
            != self.authorization.derived_image_source_digest
        ):
            self._local_failure(
                stage="identity_source_transfer",
                substage="validate_source_archive",
                description="stage_identity_source_validate",
                reason_code="source_transfer_failed",
                reserve_stage=reserve_stage,
            )
        self.expected_runner_source_digest = runner_source_digest_from_archive(
            archive_bytes
        )

        script = "\n".join(
            [
                "set -eu",
                f"mkdir -p {_quote(self.paths.repo_dir)}",
                f"mkdir -p {_quote(self.paths.model_dir)}",
                f"mkdir -p {_quote(self.paths.evidence_dir)}",
                f"mkdir -p {_quote(self.paths.receipts_dir)}",
                'AUTHORIZED_KEYS="$HOME/.ssh/authorized_keys"',
                f"KEY_MARKER={_quote(self.config.authorized_key_marker)}",
                'test -f "$AUTHORIZED_KEYS"',
                (
                    'test "$(awk -v marker="$KEY_MARKER" '
                    "'$NF == marker { count++ } END { print count + 0 }' "
                    '"$AUTHORIZED_KEYS")" = "1"'
                ),
            ]
        )
        self._checked(
            self.ssh_options.ssh_command("bash -s"),
            stage="identity_source_transfer",
            substage="identity_gate",
            description="stage_identity_gate",
            timeout=20,
            default_reason="identity_gate_failed",
            reserve_stage=reserve_stage,
            input_text=script,
        )
        self._checked(
            self.ssh_options.scp_upload_command(
                self.config.local_runner_archive,
                self.paths.source_archive_remote_path,
            ),
            stage="identity_source_transfer",
            substage="source_upload",
            description="stage_identity_source_upload",
            timeout=280,
            default_reason="source_transfer_failed",
            reserve_stage=reserve_stage,
            input_text=None,
        )
        self._record("identity_source_transfer", True)
        return self.outcomes[-1]

    # -- stage 3: pinned image pull/build/inspection/downloader attestation --

    def stage_image_preparation(self) -> StageOutcome:
        reserve_stage = "image_pull_rebuild_inspect_attestation"
        self._require_budget(reserve_stage)
        self.state = OrchestratorState.IMAGE_PREPARATION
        if self.expected_runner_source_digest is None:
            self._local_failure(
                stage="image_preparation",
                substage="source_binding",
                description="stage_image_preparation_source_binding",
                reason_code="image_preparation_failed",
                reserve_stage=reserve_stage,
            )
        authorized_archive_digest = self.authorization.derived_image_source_digest[
            len("sha256:") :
        ]
        image_tag = f"kv-truth-derived-{self.authorization.nonce}"

        script = "\n".join(
            [
                "set -eu",
                "reason=image_preparation_failed",
                (
                    'trap \'status=$?; if [ "$status" -ne 0 ]; then '
                    'echo "LLMTRACEFX_REASON=$reason" >&2; fi\' EXIT'
                ),
                self.docker.shell("pull", BASE_IMAGE_REFERENCE),
                "echo BASE_REPODIGESTS=$("
                + self.docker.shell(
                    "image",
                    "inspect",
                    BASE_IMAGE_REFERENCE,
                    "--format",
                    "{{json .RepoDigests}}",
                )
                + ")",
                "echo BASE_IMAGE_ID=$("
                + self.docker.shell(
                    "image", "inspect", BASE_IMAGE_REFERENCE, "--format", "{{.Id}}"
                )
                + ")",
                f"echo {_quote(authorized_archive_digest)}  "
                f"{_quote(self.paths.source_archive_remote_path)} | sha256sum -c -",
                f"rm -rf {_quote(self.paths.repo_dir)}",
                f"mkdir -p {_quote(self.paths.repo_dir)}",
                f"tar -xf {_quote(self.paths.source_archive_remote_path)} "
                f"-C {_quote(self.paths.repo_dir)}",
                f'test "$(cat {_quote(self.paths.repo_dir + "/" + _COMMIT_HEAD_MEMBER)})" '
                f"= {_quote(self.authorization.repository_head)}",
                f"echo EXPECTED_HEAD={_quote(self.authorization.repository_head)}",
                f"cd {_quote(self.paths.repo_dir)}",
                f"test \"$(sed -n '1p' containers/vllm-kv-truth/Containerfile)\" "
                f"= {_quote('FROM ' + BASE_IMAGE_REFERENCE)}",
                self.docker.shell(
                    "build",
                    "-q",
                    "--network",
                    "none",
                    "--label",
                    docker_run_label(self.authorization.nonce),
                    "--build-arg",
                    f"RUNNER_COMMIT={self.authorization.repository_head}",
                    "-f",
                    "containers/vllm-kv-truth/Containerfile",
                    "-t",
                    image_tag,
                    ".",
                ),
                "echo DERIVED_IMAGE_ID=$("
                + self.docker.shell(
                    "image", "inspect", image_tag, "--format", "{{.Id}}"
                )
                + ")",
                "echo DOWNLOADER_PACKAGE=$("
                + self.docker.shell(
                    "image",
                    "inspect",
                    image_tag,
                    "--format",
                    '{{ index .Config.Labels "org.llmtracefx.downloader.package" }}',
                )
                + ")",
                "echo DOWNLOADER_VERSION=$("
                + self.docker.shell(
                    "image",
                    "inspect",
                    image_tag,
                    "--format",
                    '{{ index .Config.Labels "org.llmtracefx.downloader.version" }}',
                )
                + ")",
                "echo DOWNLOADER_INTERFACE=$("
                + self.docker.shell(
                    "image",
                    "inspect",
                    image_tag,
                    "--format",
                    '{{ index .Config.Labels "org.llmtracefx.downloader.interface" }}',
                )
                + ")",
                "echo DOWNLOADER_SOURCE=$("
                + self.docker.shell(
                    "image",
                    "inspect",
                    image_tag,
                    "--format",
                    '{{ index .Config.Labels "org.llmtracefx.downloader.source" }}',
                )
                + ")",
                self.docker.shell(
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--label",
                    docker_run_label(self.authorization.nonce),
                    image_tag,
                    "python3",
                    "-m",
                    "llmtracefx.vllm_kv_truth.model_download",
                    "attest",
                ),
                "trap - EXIT",
            ]
        )
        result = self._checked(
            self.ssh_options.ssh_command("bash -s"),
            stage="image_preparation",
            substage="pull_build_inspect_attest",
            description="stage_image_preparation",
            timeout=1200,
            default_reason="image_preparation_failed",
            reserve_stage=reserve_stage,
            input_text=script,
        )
        try:
            (
                self.derived_image_id,
                self.downloader_attestation,
            ) = self._verify_image_preparation_output(result.stdout)
        except HostOrchestrationError as exc:
            reason = (
                exc.reason_code
                if exc.reason_code in _SAFE_REASON_MESSAGES
                else "image_preparation_failed"
            )
            self._local_failure(
                stage="image_preparation",
                substage="verify_attestation",
                description="stage_image_preparation_verify",
                reason_code=reason,
                reserve_stage=reserve_stage,
            )
        self._record("image_preparation", True)
        return self.outcomes[-1]

    def _verify_image_preparation_output(
        self, stdout: str
    ) -> tuple[str, dict[str, str]]:
        markers = dict(
            line.strip().split("=", 1)
            for line in stdout.splitlines()
            if "=" in line
            and line.strip().split("=", 1)[0]
            in {
                "BASE_REPODIGESTS",
                "BASE_IMAGE_ID",
                "EXPECTED_HEAD",
                "DERIVED_IMAGE_ID",
                "DOWNLOADER_PACKAGE",
                "DOWNLOADER_VERSION",
                "DOWNLOADER_INTERFACE",
                "DOWNLOADER_SOURCE",
            }
        )
        if "BASE_REPODIGESTS" not in markers:
            raise HostOrchestrationError(
                "image preparation output did not include base RepoDigests"
            )
        try:
            digests = json.loads(markers["BASE_REPODIGESTS"])
        except ValueError as exc:
            raise HostOrchestrationError(
                "image preparation RepoDigests output was not valid JSON"
            ) from exc
        expected_digest = BASE_IMAGE_REFERENCE.split("@", 1)[-1]
        if not any(entry.endswith(expected_digest) for entry in digests):
            raise HostOrchestrationError(
                "pulled base image RepoDigests do not include the pinned digest"
            )
        if "EXPECTED_HEAD" not in markers:
            raise HostOrchestrationError(
                "image preparation output did not confirm the extracted source commit"
            )
        remote_head = markers["EXPECTED_HEAD"].strip()
        if remote_head != self.authorization.repository_head:
            raise HostOrchestrationError(
                "remote-confirmed source commit does not match the "
                "authorization's repository_head "
                f"({remote_head} != {self.authorization.repository_head})"
            )
        if "BASE_IMAGE_ID" not in markers or "DERIVED_IMAGE_ID" not in markers:
            raise HostOrchestrationError(
                "image preparation output did not include both base and derived "
                "image IDs"
            )
        base_id = markers["BASE_IMAGE_ID"].strip()
        derived_id = markers["DERIVED_IMAGE_ID"].strip()
        if _SHA256_REF.fullmatch(base_id) is None:
            raise HostOrchestrationError("base image id is malformed")
        if _SHA256_REF.fullmatch(derived_id) is None or derived_id == base_id:
            raise HostOrchestrationError(
                "derived image id is malformed or identical to the base image id"
            )
        expected_downloader = {
            "package": DOWNLOADER_PACKAGE,
            "version": DOWNLOADER_VERSION,
            "interface": DOWNLOADER_INTERFACE,
            "source": DOWNLOADER_SOURCE,
        }
        label_attestation = {
            key.removeprefix("DOWNLOADER_").lower(): markers.get(key, "")
            for key in (
                "DOWNLOADER_PACKAGE",
                "DOWNLOADER_VERSION",
                "DOWNLOADER_INTERFACE",
                "DOWNLOADER_SOURCE",
            )
        }
        if label_attestation != expected_downloader:
            reason = (
                "model_download_version_mismatch"
                if all(
                    label_attestation.get(key) == expected_downloader[key]
                    for key in ("package", "interface", "source")
                )
                else "model_download_interface_missing"
            )
            raise HostOrchestrationError(
                _SAFE_REASON_MESSAGES[reason][1],
                reason_code=reason,
            )
        runtime_lines = [
            line.strip()
            for line in stdout.splitlines()
            if line.strip().startswith("{") and '"package"' in line
        ]
        if len(runtime_lines) != 1:
            raise HostOrchestrationError(
                _SAFE_REASON_MESSAGES["model_download_interface_missing"][1],
                reason_code="model_download_interface_missing",
            )
        try:
            runtime_attestation = json.loads(runtime_lines[0])
        except ValueError as exc:
            raise HostOrchestrationError(
                _SAFE_REASON_MESSAGES["model_download_interface_missing"][1],
                reason_code="model_download_interface_missing",
            ) from exc
        if runtime_attestation != {"schema_version": "1", **expected_downloader}:
            reason = (
                "model_download_version_mismatch"
                if runtime_attestation.get("version") != DOWNLOADER_VERSION
                else "model_download_interface_missing"
            )
            raise HostOrchestrationError(
                _SAFE_REASON_MESSAGES[reason][1],
                reason_code=reason,
            )
        return derived_id, expected_downloader

    # -- stage 4: in-image model acquisition and host inventory verification

    def _persist_model_acquisition_receipt(
        self,
        *,
        download_attestation: Mapping[str, Any],
    ) -> None:
        payload = {
            "schema_version": "2",
            "protocol_id": PROTOCOL_ID,
            "authorization_sha256": self.authorization.authorization_sha256,
            "docker_execution_mode": self.docker.mode.value,
            "docker_execution_config_sha256": (
                self.authorization.docker_execution_config_sha256
            ),
            "derived_image_id": self._require_derived_image_id(),
            "base_image_reference": BASE_IMAGE_REFERENCE,
            "network_mode": "bridge",
            "container_label": docker_run_label(self.authorization.nonce),
            "downloader": dict(download_attestation),
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_inventory_sha256": self.authorization.model_inventory_sha256,
            "verified_file_count": EXPECTED_MODEL_FILE_COUNT,
            "verified_total_bytes": EXPECTED_MODEL_BYTES,
        }
        directory = self.config.local_evidence_dir
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = directory / "private-model-acquisition-receipt.json"
        temporary = directory / f".model-acquisition-receipt.{os.getpid()}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(temporary, flags, 0o600)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(canonical_json(payload) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()

    def stage_model_acquisition(self) -> StageOutcome:
        reserve_stage = "model_acquisition_verification"
        self._require_budget(reserve_stage)
        self.state = OrchestratorState.MODEL_ACQUISITION
        derived_image_id = self._require_derived_image_id()
        if self.downloader_attestation is None:
            self._local_failure(
                stage="model_acquisition",
                substage="downloader_binding",
                description="stage_model_acquisition_binding",
                reason_code="model_download_interface_missing",
                reserve_stage=reserve_stage,
            )
        download_argv = build_model_download_argv(
            docker=self.docker,
            authorization=self.authorization,
            paths=self.paths,
            derived_image_id=derived_image_id,
        )
        download_script = "\n".join(
            [
                "set -eu",
                f"rm -rf {_quote(self.paths.model_dir)} "
                f"{_quote(self.paths.hf_scratch_dir)}",
                f"mkdir -p {_quote(self.paths.model_dir)} "
                f"{_quote(self.paths.hf_scratch_dir)}",
                "cleanup_download_scratch() { "
                f"rm -rf {_quote(self.paths.hf_scratch_dir)} "
                f"{_quote(self.paths.model_dir + '/.cache')}; "
                "}",
                "trap cleanup_download_scratch EXIT HUP INT TERM",
                " ".join(_quote(part) for part in download_argv),
                "cleanup_download_scratch",
                "trap - EXIT HUP INT TERM",
            ]
        )
        result = self._checked(
            self.ssh_options.ssh_command("bash -s"),
            stage="model_acquisition",
            substage="container_download",
            description="stage_model_acquisition_download",
            timeout=1800,
            default_reason="model_download_failed",
            reserve_stage=reserve_stage,
            input_text=download_script,
        )
        receipt_lines = [
            line.strip()
            for line in result.stdout.splitlines()
            if line.strip().startswith("{") and '"model_revision"' in line
        ]
        try:
            download_attestation = json.loads(receipt_lines[-1])
        except (IndexError, ValueError):
            self._local_failure(
                stage="model_acquisition",
                substage="download_receipt",
                description="stage_model_acquisition_receipt",
                reason_code="model_download_failed",
                reserve_stage=reserve_stage,
            )
        expected_download_attestation = {
            "schema_version": "1",
            **self.downloader_attestation,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
        }
        if download_attestation != expected_download_attestation:
            self._local_failure(
                stage="model_acquisition",
                substage="download_receipt",
                description="stage_model_acquisition_receipt",
                reason_code="model_download_interface_missing",
                reserve_stage=reserve_stage,
            )
        verification_script = build_model_inventory_verification_script(self.paths)
        self._checked(
            self.ssh_options.ssh_command("bash -s"),
            stage="model_acquisition",
            substage="inventory_verify",
            description="stage_model_acquisition_verify",
            timeout=600,
            default_reason="model_inventory_mismatch",
            reserve_stage=reserve_stage,
            input_text=verification_script,
        )
        self._persist_model_acquisition_receipt(
            download_attestation=download_attestation
        )
        self._record("model_acquisition", True)
        return self.outcomes[-1]

    # -- stage 5: no-warmup canary -----------------------------------------

    def stage_canary(self) -> StageOutcome:
        self._require_budget("no_warmup_canary_event_feasibility_gate")
        self.state = OrchestratorState.CANARY
        invocation = LaneInvocation(
            lane="B",
            output_relative_path="canary.json",
            container_name=container_name(self.authorization.nonce, "canary"),
        )
        argv = build_docker_run_argv(
            docker=self.docker,
            authorization=self.authorization,
            paths=self.paths,
            invocation=invocation,
            derived_image_id=self._require_derived_image_id(),
        )
        self._checked(
            self.ssh_options.ssh_command(" ".join(_quote(part) for part in argv)),
            stage="canary",
            substage="event_feasibility",
            description="stage_canary",
            timeout=900,
            default_reason="canary_failed",
            reserve_stage="no_warmup_canary_event_feasibility_gate",
            input_text=None,
        )
        self._record("canary", True)
        return self.outcomes[-1]

    # -- stage 6: four fresh AB/BA/BA/AB pairs ------------------------------

    def stage_four_ab_pairs(self) -> tuple[StageOutcome, ...]:
        self._require_budget("four_fresh_ab_lifecycle_pairs")
        self.state = OrchestratorState.AB_PAIRS
        outcomes: list[StageOutcome] = []
        for pair_index, order in enumerate(AB_PAIR_ORDER, start=1):
            for slot, lane in enumerate(order, start=1):
                tag = f"pair{pair_index}-slot{slot}-{lane.lower()}"
                invocation = LaneInvocation(
                    lane=lane,
                    output_relative_path=f"{tag}.json",
                    container_name=container_name(self.authorization.nonce, tag),
                )
                argv = build_docker_run_argv(
                    docker=self.docker,
                    authorization=self.authorization,
                    paths=self.paths,
                    invocation=invocation,
                    derived_image_id=self._require_derived_image_id(),
                )
                self._checked(
                    self.ssh_options.ssh_command(
                        " ".join(_quote(part) for part in argv)
                    ),
                    stage="four_ab_pairs",
                    substage=tag,
                    description=f"stage_four_ab_pairs[{tag}]",
                    timeout=900,
                    default_reason="pair_lane_failed",
                    reserve_stage="four_fresh_ab_lifecycle_pairs",
                    input_text=None,
                )
                self._record(tag, True)
                outcomes.append(self.outcomes[-1])
        return tuple(outcomes)

    # -- stage 7: fixed eviction lane ---------------------------------------

    def stage_eviction_lane(self) -> StageOutcome:
        self._require_budget("fixed_eviction_lane")
        self.state = OrchestratorState.EVICTION_LANE
        invocation = LaneInvocation(
            lane="eviction",
            output_relative_path="eviction.json",
            container_name=container_name(self.authorization.nonce, "eviction"),
        )
        argv = build_docker_run_argv(
            docker=self.docker,
            authorization=self.authorization,
            paths=self.paths,
            invocation=invocation,
            derived_image_id=self._require_derived_image_id(),
        )
        self._checked(
            self.ssh_options.ssh_command(" ".join(_quote(part) for part in argv)),
            stage="eviction_lane",
            substage="fixed_eviction",
            description="stage_eviction_lane",
            timeout=900,
            default_reason="eviction_lane_failed",
            reserve_stage="fixed_eviction_lane",
            input_text=None,
        )
        self._record("eviction_lane", True)
        return self.outcomes[-1]

    # -- stage 8: private verify / redact / report / export -----------------

    def _load_verified_lane_receipt(
        self, evidence_dir: Path, tag: str
    ) -> dict[str, Any]:
        """Load and locally verify one lane's persisted receipt.

        :func:`kv_truth_runner.verify_protocol_receipt` re-derives the
        receipt's own canonical hash from its contents and refuses any
        mismatch -- this is what actually detects tampering/replacement of
        a transferred receipt, not just the outer archive digest check.
        """

        receipt_path = evidence_dir / f"{tag}.json"
        try:
            receipt = verify_protocol_receipt(receipt_path)
        except (KVTruthProtocolError, OSError, ValueError) as exc:
            raise HostOrchestrationError(
                f"lane receipt {tag!r} failed local verification: {exc}"
            ) from exc
        if receipt.protocol_id != PROTOCOL_ID:
            raise HostOrchestrationError(
                f"lane receipt {tag!r} has an unexpected protocol_id"
            )
        expected_lane = (
            "B"
            if tag == "canary"
            else "eviction" if tag == "eviction" else tag.rsplit("-", 1)[-1].upper()
        )
        if receipt.lane != expected_lane:
            raise HostOrchestrationError(f"lane receipt {tag!r} has an unexpected lane")
        if not receipt.lane_result.get("all_boundaries_valid", False):
            raise HostOrchestrationError(
                f"lane receipt {tag!r} contains an invalid capture boundary"
            )
        if receipt.runtime_attestation is None:
            raise HostOrchestrationError(
                f"lane receipt {tag!r} has no runtime attestation"
            )
        attestation = receipt.runtime_attestation
        identity = attestation["identity"]
        expected_identity = {
            "repository_commit": self.authorization.repository_head,
            "image_repository_digest": BASE_IMAGE_REFERENCE,
            "image_id": self._require_derived_image_id(),
            "vllm_version": REQUIRED_VLLM_VERSION,
            "vllm_commit": REQUIRED_VLLM_COMMIT,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "experiment_nonce": self.authorization.nonce,
        }
        model_inventory_digest, tokenizer_artifact_digest = (
            _expected_runtime_model_digests()
        )
        if self.expected_runner_source_digest is None:
            raise HostOrchestrationError(
                "authorized runner source digest was not established"
            )
        expected_identity.update(
            {
                "model_inventory_digest": model_inventory_digest,
                "tokenizer_artifact_digest": tokenizer_artifact_digest,
                "runner_source_digest": self.expected_runner_source_digest,
            }
        )
        mismatched = [
            key
            for key, expected in expected_identity.items()
            if identity.get(key) != expected
        ]
        if mismatched:
            raise HostOrchestrationError(
                f"lane receipt {tag!r} runtime identity does not match "
                f"authorization/image pins: {mismatched}"
            )
        events = attestation["kv_events_config"]
        if expected_lane in {"B", "eviction"} and (
            events.get("first_sequence") is None
            or events.get("last_sequence") is None
            or events.get("capture_end_monotonic", 0)
            <= events.get("capture_start_monotonic", 0)
        ):
            raise HostOrchestrationError(
                f"lane receipt {tag!r} has no valid measured KV-event boundary"
            )
        payload = receipt.to_dict()
        if not isinstance(payload, dict) or not all(
            isinstance(key, str) for key in payload
        ):
            raise HostOrchestrationError(
                f"lane receipt {tag!r} did not serialize to a string-keyed object"
            )
        return {key: value for key, value in payload.items() if isinstance(key, str)}

    def _build_claim_matrix_and_lane_receipts(
        self, evidence_dir: Path
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Verify every executed lane's receipt and build the claim matrix.

        Only the four fresh "B" lanes and the eviction lane feed cache-reuse
        claims (the plan's claim matrix is about cache-enabled behaviour);
        the canary and the four "A" lanes are cache-disabled output-identity
        controls and are recorded in ``lane_receipts`` for completeness but
        never scored against ``expected_reusable_tokens``.
        """

        lane_receipts: dict[str, Any] = {}
        for tag in ("canary", *ab_pair_lane_tags(), "eviction"):
            lane_receipts[tag] = self._load_verified_lane_receipt(evidence_dir, tag)

        claims: list[Any] = []
        for tag in b_lane_output_tags():
            lane_result = lane_receipts[tag]["lane_result"]
            salt_entry = evidence.build_salt_isolation_claim(
                lane_result, salt_supported=CACHE_SALT_SUPPORT_CONFIRMED
            )
            for entry in evidence.build_claim_matrix(lane_result):
                claims.append(
                    salt_entry if entry.scenario == "namespace_isolation" else entry
                )
        claims.append(
            evidence.build_eviction_claim(lane_receipts["eviction"]["lane_result"])
        )
        return tuple(claims), lane_receipts

    def stage_transfer_evidence(self, local_bundle_dir: Path) -> StageOutcome:
        self._require_budget("private_verify_redact_report_export")
        self.state = OrchestratorState.EVIDENCE_EXPORT
        remote_tar = f"{self.config.remote_workspace}/evidence.tar"
        self._checked(
            self.ssh_options.ssh_command(
                f"tar -cf {_quote(remote_tar)} -C "
                f"{_quote(self.config.remote_workspace)} evidence receipts"
            ),
            stage="evidence_transfer",
            substage="archive",
            description="stage_transfer_evidence_archive",
            timeout=300,
            default_reason="evidence_archive_failed",
            reserve_stage="private_verify_redact_report_export",
            input_text=None,
        )
        digest_result = self._checked(
            self.ssh_options.ssh_command(f"sha256sum {_quote(remote_tar)}"),
            stage="evidence_transfer",
            substage="digest",
            description="stage_transfer_evidence_digest",
            timeout=60,
            default_reason="evidence_digest_failed",
            reserve_stage="private_verify_redact_report_export",
            input_text=None,
        )
        digest_fields = digest_result.stdout.split()
        if not digest_fields:
            self._local_failure(
                stage="evidence_transfer",
                substage="verify_remote_digest",
                description="stage_transfer_evidence_digest_verify",
                reason_code="evidence_digest_failed",
                reserve_stage="private_verify_redact_report_export",
            )
        remote_digest = digest_fields[0].strip()
        if _SHA256_HEX.fullmatch(remote_digest) is None:
            self._local_failure(
                stage="evidence_transfer",
                substage="verify_remote_digest",
                description="stage_transfer_evidence_digest_verify",
                reason_code="evidence_digest_failed",
                reserve_stage="private_verify_redact_report_export",
            )
        local_bundle_dir.mkdir(parents=True, exist_ok=True)
        local_tar = local_bundle_dir / "evidence.tar"
        self._checked(
            self.ssh_options.scp_download_command(remote_tar, local_tar),
            stage="evidence_transfer",
            substage="download",
            description="stage_transfer_evidence_download",
            timeout=300,
            default_reason="evidence_download_failed",
            reserve_stage="private_verify_redact_report_export",
            input_text=None,
        )
        try:
            local_bytes = read_bounded_regular_bytes(
                local_tar,
                MAX_SOURCE_ARCHIVE_BYTES,
            )
        except (ArtifactReadError, OSError):
            self._local_failure(
                stage="evidence_transfer",
                substage="read_downloaded_archive",
                description="stage_transfer_evidence_local_read",
                reason_code="evidence_download_failed",
                reserve_stage="private_verify_redact_report_export",
            )
        local_digest = hashlib.sha256(local_bytes).hexdigest()
        if local_digest != remote_digest:
            self._local_failure(
                stage="evidence_transfer",
                substage="verify_downloaded_digest",
                description="stage_transfer_evidence_local_digest_verify",
                reason_code="evidence_download_failed",
                reserve_stage="private_verify_redact_report_export",
            )
        raw_evidence_dir = local_bundle_dir / "raw_evidence"
        try:
            extract_safe_tar(local_bytes, raw_evidence_dir)
            claim_matrix, lane_receipts = self._build_claim_matrix_and_lane_receipts(
                raw_evidence_dir / "evidence"
            )
        except (ArtifactReadError, HostOrchestrationError, OSError, tarfile.TarError):
            self._local_failure(
                stage="evidence_transfer",
                substage="verify_downloaded_archive",
                description="stage_transfer_evidence_local_archive_verify",
                reason_code="evidence_download_failed",
                reserve_stage="private_verify_redact_report_export",
            )
        private_bundle = evidence.PrivateEvidenceBundle(
            run_mode=evidence.RUN_MODE_REAL_RUN,
            experiment_nonce=self.authorization.nonce,
            authorization=self.authorization.redact(),
            ssh_options_public_record=self.ssh_options.public_record(),
            lane_receipts=lane_receipts,
            claim_matrix=claim_matrix,
            list_rate_ledger=evidence.ListRateLedger(
                entries=(self._ledger_entry("evidence_transferred_and_verified"),)
            ),
            teardown_receipt=None,
        )
        private_bundle.write(local_bundle_dir / "private_bundle.json")
        self._record("transfer_evidence", True, detail=local_digest)
        return self.outcomes[-1]

    # -- stage 9: teardown ----------------------------------------------------

    def _finalize_evidence_bundle(
        self,
        local_bundle_dir: Path,
        *,
        residual_containers: int,
        residual_gpu_processes: int,
    ) -> None:
        """Patch the teardown receipt into the private bundle and publish
        the deterministic public-redacted bundle -- only if the private
        bundle actually exists (i.e. ``stage_transfer_evidence`` completed
        on this run; an earlier failed stage means there is nothing to
        finalize, and teardown must still proceed regardless)."""

        private_path = local_bundle_dir / "private_bundle.json"
        if not private_path.exists():
            return
        private_bundle = evidence.PrivateEvidenceBundle.read(private_path)
        teardown_receipt = evidence.TeardownReceipt(
            residual_containers=residual_containers,
            residual_gpu_processes=residual_gpu_processes,
            evidence_transferred_and_verified=True,
            shutdown_issued=True,
            safe_to_terminate_message_emitted=True,
        )
        finalized = replace(
            private_bundle,
            teardown_receipt=teardown_receipt,
            list_rate_ledger=evidence.ListRateLedger(
                entries=(
                    *private_bundle.list_rate_ledger.entries,
                    self._ledger_entry("shutdown_issued"),
                )
            ),
        )
        finalized.write(private_path)
        public_bundle = evidence.PublicRedactedBundle.from_private(finalized)
        evidence.write_public_bundle_directory(
            public_bundle, local_bundle_dir / "public"
        )

    def stage_teardown(self, local_bundle_dir: Path) -> StageOutcome:
        """Run teardown and set the terminal state.

        The state ends COMPLETE only when teardown succeeds and no earlier
        outcome failed. Otherwise it ends FAILED."""

        earlier_failure = any(not outcome.ok for outcome in self.outcomes)
        self.state = OrchestratorState.TEARDOWN
        try:
            self._execute_teardown(local_bundle_dir)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            self.state = OrchestratorState.FAILED
            self._record("teardown", False, detail=type(exc).__name__)
            raise
        self._record("teardown", True)
        self.state = (
            OrchestratorState.FAILED if earlier_failure else OrchestratorState.COMPLETE
        )
        print("SAFE TO TERMINATE INSTANCE NOW")
        return self.outcomes[-1]

    def _execute_teardown(self, local_bundle_dir: Path) -> None:
        nonce = self.authorization.nonce
        label_filter = f"label={docker_run_label(nonce)}"
        running_containers = self.docker.shell("ps", "-q", "--filter", label_filter)
        all_containers = self.docker.shell("ps", "-aq", "--filter", label_filter)
        labeled_images = self.docker.shell("images", "-q", "--filter", label_filter)
        stop_containers = self.docker.xargs_shell("stop")
        remove_containers = self.docker.xargs_shell("rm", "-f")
        remove_images = self.docker.xargs_shell("rmi", "-f")
        remove_base_image = self.docker.shell("rmi", "-f", BASE_IMAGE_REFERENCE)
        residual_containers_command = self.docker.shell("ps", "-aq")
        script = "\n".join(
            [
                "set -u",
                "cleanup_failed=0",
                "shutdown_attempted=0",
                "finish_teardown() {",
                "  status=$?",
                "  trap - EXIT",
                '  if [ "$status" -ne 0 ]; then cleanup_failed=1; fi',
                "  shutdown_failed=0",
                '  if [ "$shutdown_attempted" -eq 0 ]; then',
                "    shutdown_attempted=1",
                "    if sudo -n shutdown -h +1; then",
                '      echo "SHUTDOWN_ISSUED=1"',
                "    else",
                "      shutdown_failed=1",
                "    fi",
                "  fi",
                (
                    '  if [ "$cleanup_failed" -ne 0 ] && '
                    '[ "$shutdown_failed" -ne 0 ]; then'
                ),
                '    echo "LLMTRACEFX_REASON=teardown_cleanup_and_shutdown_failed" >&2',
                "    exit 1",
                "  fi",
                '  if [ "$shutdown_failed" -ne 0 ]; then',
                '    echo "LLMTRACEFX_REASON=teardown_shutdown_failed" >&2',
                "    exit 1",
                "  fi",
                '  if [ "$cleanup_failed" -ne 0 ]; then',
                '    echo "LLMTRACEFX_REASON=teardown_cleanup_failed" >&2',
                "    exit 1",
                "  fi",
                "  exit 0",
                "}",
                "trap finish_teardown EXIT",
                f"if RUNNING_CONTAINERS=$({running_containers}); then",
                '  if [ -n "$RUNNING_CONTAINERS" ]; then',
                "    printf '%s\\n' \"$RUNNING_CONTAINERS\" | "
                f"{stop_containers} || cleanup_failed=1",
                "  fi",
                "else",
                "  cleanup_failed=1",
                "fi",
                f"if ALL_RUN_CONTAINERS=$({all_containers}); then",
                '  if [ -n "$ALL_RUN_CONTAINERS" ]; then',
                "    printf '%s\\n' \"$ALL_RUN_CONTAINERS\" | "
                f"{remove_containers} || cleanup_failed=1",
                "  fi",
                "else",
                "  cleanup_failed=1",
                "fi",
                f"if LABELED_IMAGES=$({labeled_images}); then",
                '  if [ -n "$LABELED_IMAGES" ]; then',
                "    printf '%s\\n' \"$LABELED_IMAGES\" | "
                "awk '!seen[$0]++' | "
                f"{remove_images} || cleanup_failed=1",
                "  fi",
                "else",
                "  cleanup_failed=1",
                "fi",
                f"{remove_base_image} || true",
                f"rm -rf {_quote(self.paths.model_dir)} || cleanup_failed=1",
                f"rm -rf {_quote(self.paths.repo_dir)} || cleanup_failed=1",
                f"rm -rf {_quote(self.paths.evidence_dir)} || cleanup_failed=1",
                f"rm -rf {_quote(self.paths.receipts_dir)} || cleanup_failed=1",
                f"rm -rf {_quote(self.paths.hf_scratch_dir)} || cleanup_failed=1",
                f"rm -f {_quote(self.paths.source_archive_remote_path)} "
                "|| cleanup_failed=1",
                f"rm -f {_quote(self.config.remote_workspace + '/evidence.tar')} "
                "|| cleanup_failed=1",
                "remove_authorized_key() {",
                '  AUTHORIZED_KEYS="$HOME/.ssh/authorized_keys"',
                f"  KEY_MARKER={_quote(self.config.authorized_key_marker)}",
                '  test -f "$AUTHORIZED_KEYS" || return 1',
                (
                    '  KEY_TMP=$(mktemp "$HOME/.ssh/authorized_keys.llmtracefx.XXXXXX") '
                    "|| return 1"
                ),
                (
                    "  if ! awk -v marker=\"$KEY_MARKER\" '$NF != marker' "
                    '"$AUTHORIZED_KEYS" > "$KEY_TMP"; then'
                ),
                '    rm -f "$KEY_TMP"',
                "    return 1",
                "  fi",
                (
                    '  chmod --reference="$AUTHORIZED_KEYS" "$KEY_TMP" || '
                    '{ rm -f "$KEY_TMP"; return 1; }'
                ),
                '  mv "$KEY_TMP" "$AUTHORIZED_KEYS" || { rm -f "$KEY_TMP"; return 1; }',
                (
                    '  test "$(awk -v marker="$KEY_MARKER" '
                    "'$NF == marker { count++ } END { print count + 0 }' "
                    '"$AUTHORIZED_KEYS")" = "0"'
                ),
                "}",
                "remove_authorized_key || cleanup_failed=1",
                f"if RESIDUAL_CONTAINER_IDS=$({residual_containers_command}); then",
                (
                    "  echo \"RESIDUAL_CONTAINERS=$(printf '%s\\n' "
                    '"$RESIDUAL_CONTAINER_IDS" | '
                    'sed "/^[[:space:]]*$/d" | wc -l)"'
                ),
                "else",
                "  cleanup_failed=1",
                "fi",
                (
                    "if RESIDUAL_GPU_PIDS=$(nvidia-smi "
                    "--query-compute-apps=pid --format=csv,noheader 2>/dev/null); then"
                ),
                (
                    "  echo \"RESIDUAL_GPU_PROCESSES=$(printf '%s\\n' "
                    '"$RESIDUAL_GPU_PIDS" | '
                    'sed "/^[[:space:]]*$/d" | wc -l)"'
                ),
                "else",
                "  cleanup_failed=1",
                "fi",
                f"if [ -d {_quote(self.config.remote_workspace)} ]; then "
                f"rmdir {_quote(self.config.remote_workspace)} "
                "|| cleanup_failed=1; fi",
                'echo "TEARDOWN_SCRIPT_COMPLETE=1"',
                "exit 0",
            ]
        )
        result = self._checked(
            self.ssh_options.ssh_command("bash -s"),
            stage="teardown",
            substage="cleanup_key_removal_shutdown",
            description="stage_teardown_cleanup",
            timeout=300,
            default_reason="teardown_outcome_unknown",
            reserve_stage=None,
            input_text=script,
        )
        try:
            residual_containers, residual_gpu_processes = self._verify_teardown_output(
                result.stdout
            )
        except (HostOrchestrationError, ValueError):
            reason_code = (
                "teardown_shutdown_failed"
                if "SHUTDOWN_ISSUED=1" not in result.stdout.splitlines()
                else "teardown_cleanup_failed"
            )
            self._local_failure(
                stage="teardown",
                substage="verify_cleanup_shutdown",
                description="stage_teardown_verify",
                reason_code=reason_code,
                reserve_stage=None,
            )
        self._finalize_evidence_bundle(
            local_bundle_dir,
            residual_containers=residual_containers,
            residual_gpu_processes=residual_gpu_processes,
        )

    def _verify_teardown_output(self, stdout: str) -> tuple[int, int]:
        markers = dict(
            line.split("=", 1)
            for line in stdout.splitlines()
            if "=" in line
            and line.split("=", 1)[0]
            in {
                "RESIDUAL_CONTAINERS",
                "RESIDUAL_GPU_PROCESSES",
                "SHUTDOWN_ISSUED",
                "TEARDOWN_SCRIPT_COMPLETE",
            }
        )
        if (
            "RESIDUAL_CONTAINERS" not in markers
            or "RESIDUAL_GPU_PROCESSES" not in markers
            or markers.get("SHUTDOWN_ISSUED") != "1"
            or markers.get("TEARDOWN_SCRIPT_COMPLETE") != "1"
        ):
            raise HostOrchestrationError(
                "teardown residual-state check produced no parsable markers"
            )
        residual_containers = int(markers["RESIDUAL_CONTAINERS"].strip())
        residual_gpu_processes = int(markers["RESIDUAL_GPU_PROCESSES"].strip())
        if residual_containers != 0:
            raise HostOrchestrationError("residual containers remain after teardown")
        if residual_gpu_processes != 0:
            raise HostOrchestrationError(
                "residual GPU compute processes remain after teardown"
            )
        return residual_containers, residual_gpu_processes

    # -- top-level, interruption-safe run ------------------------------------

    def run(self, *, local_evidence_bundle_dir: Path) -> tuple[StageOutcome, ...]:
        """Execute every stage in order; teardown always runs in ``finally``,
        even if an earlier stage raised or the process is interrupted."""

        installed_handlers: dict[int, Any] = {}
        failure: BaseException | None = None
        teardown_failure: BaseException | None = None
        pending_teardown_signals: list[int] = []
        teardown_started = False

        def handle_termination(signum: int, _frame: Any) -> None:
            if teardown_started:
                pending_teardown_signals.append(signum)
                return
            error = HostOrchestrationError(
                "the coordinator received a termination signal",
                stage="run",
                substage="signal",
                reason_code="run_interrupted",
                signal_number=signum,
            )
            raise error

        for signal_name in ("SIGTERM", "SIGHUP"):
            signum = getattr(signal, signal_name, None)
            if signum is None:
                continue
            try:
                installed_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, handle_termination)
            except (OSError, ValueError):
                installed_handlers.pop(signum, None)

        try:
            self.stage_preflight()
            self.stage_identity_gate()
            self.stage_image_preparation()
            self.stage_model_acquisition()
            self.stage_canary()
            self.stage_four_ab_pairs()
            self.stage_eviction_lane()
            self.stage_transfer_evidence(local_evidence_bundle_dir)
            # This assignment remains inside the protected try suite. A signal
            # before it is caught below; a signal after it is deferred.
            teardown_started = True
        except BaseException as exc:  # noqa: BLE001 - deliberate: teardown
            # must run on every possible exit path, including
            # KeyboardInterrupt, before the exception propagates.
            teardown_started = True
            self.state = OrchestratorState.FAILED
            self._record("run", False, detail=type(exc).__name__)
            failure = exc
        finally:
            try:
                self.stage_teardown(local_evidence_bundle_dir)
            except BaseException as exc:  # noqa: BLE001 - preserved below
                teardown_failure = exc
            finally:
                for signum, previous_handler in installed_handlers.items():
                    signal.signal(signum, previous_handler)
        if pending_teardown_signals and failure is None:
            # A signal deferred during teardown still fails the run.
            self._record("run", False, detail="HostOrchestrationError")
        if (
            failure is not None
            or teardown_failure is not None
            or pending_teardown_signals
        ):
            self.state = OrchestratorState.FAILED
        signal_number = (
            pending_teardown_signals[-1]
            if pending_teardown_signals
            else getattr(failure, "signal_number", None)
        )
        if isinstance(signal_number, int):
            interrupted = (
                failure
                if isinstance(failure, HostOrchestrationError)
                and failure.signal_number == signal_number
                else HostOrchestrationError(
                    "the coordinator received a termination signal",
                    stage="run",
                    substage="signal",
                    reason_code="run_interrupted",
                    signal_number=signal_number,
                )
            )
            if teardown_failure is not None:
                raise interrupted from teardown_failure
            raise interrupted
        if teardown_failure is not None:
            if failure is not None:
                raise teardown_failure from failure
            raise teardown_failure
        if failure is not None:
            raise failure
        return tuple(self.outcomes)
