"""Optional vLLM KV cache event subscriber that records engine-attested evidence.

The wire protocol is pinned to vLLM commit
``1ae1b64807ff6be2a0d3f942dbad0a59a663a02a`` (see ``VLLM_KV_EVENT_SOURCES``):

* Transport: ZeroMQ. ``ZmqEventPublisher`` uses a PUB socket. It binds when the
  endpoint contains ``*`` or ``::``, or uses ipc/inproc. Otherwise it connects.
  The default endpoint is ``tcp://*:5557`` and the default topic is ``""``.
* Message: multipart ``(topic, seq, payload)``. ``seq`` is an 8 byte big-endian
  counter that starts at 0. ``payload`` is msgpack encoded by msgspec.
* ``KVEventBatch`` is ``array_like``, so it is the array
  ``[ts, events, data_parallel_rank]`` (msgspec writes a null rank as nil).
  A two element ``[ts, events]`` form is also accepted.
* Events are tagged structs. Each one is a map with a ``"type"`` key set to
  ``BlockStored``, ``BlockRemoved`` or ``AllBlocksCleared``. Fields equal to
  their default are omitted.
* Block hashes are a uint64 (the low 64 bits of the engine hash) when
  ``VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES`` is on (the default), else raw bytes.
* Replay: a ROUTER socket takes ``[identity, b"", start_seq]`` and answers with
  ``[identity, b"", topic, seq, payload]`` per buffered batch, then an end
  marker whose ``seq`` is ``-1`` as a signed 8 byte value.

pyzmq is imported only when a live subscription is opened. Decoding uses a
small built-in msgpack reader, so msgspec is not required.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmtracefx.evidence.core import canonical_json
from llmtracefx.optimizer.schema import SchemaValidationError

from .schema import CacheEventRecord, EvidenceBasis

VLLM_KV_EVENTS_COMMIT = "1ae1b64807ff6be2a0d3f942dbad0a59a663a02a"
_SOURCE = f"https://github.com/vllm-project/vllm/blob/{VLLM_KV_EVENTS_COMMIT}"
VLLM_KV_EVENT_SOURCES = (
    f"{_SOURCE}/vllm/config/kv_events.py#L10-L54",
    f"{_SOURCE}/vllm/distributed/kv_events.py#L31-L149",
    f"{_SOURCE}/vllm/distributed/kv_events.py#L313-L567",
    f"{_SOURCE}/vllm/v1/core/kv_cache_utils.py#L55-L83",
    f"{_SOURCE}/vllm/v1/core/block_pool.py#L346-L397",
    f"{_SOURCE}/examples/features/kv_events/kv_events_subscriber.py",
)
KV_CAPTURE_SCHEMA_VERSION = "1"
KV_CAPTURE_KIND = "vllm_kv_event_capture"
EVENTS_FILE = "vllm-kv-events.jsonl"
BATCHES_FILE = "vllm-kv-batches.jsonl"
SUMMARY_FILE = "vllm-kv-summary.json"
FRAMES_FILE = "vllm-kv-frames.jsonl"
KV_CAPTURE_FILES = (EVENTS_FILE, BATCHES_FILE, SUMMARY_FILE, FRAMES_FILE)

END_SEQ = (-1).to_bytes(8, "big", signed=True)
SEQUENCE_BITS = 20
UINT64_MAX = (1 << 64) - 1

BLOCK_STORED = "BlockStored"
BLOCK_REMOVED = "BlockRemoved"
ALL_BLOCKS_CLEARED = "AllBlocksCleared"
_EVENT_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    BLOCK_STORED: (
        frozenset(
            {
                "block_hashes",
                "parent_block_hash",
                "token_ids",
                "block_size",
                "lora_id",
                "medium",
                "lora_name",
            }
        ),
        frozenset(
            {
                "extra_keys",
                "group_idx",
                "kv_cache_spec_kind",
                "kv_cache_spec_sliding_window",
                "locality",
                "ownership",
                "session_id",
                "lookahead_token_ids",
            }
        ),
    ),
    BLOCK_REMOVED: (
        frozenset({"block_hashes", "medium"}),
        frozenset({"group_idx", "locality", "ownership"}),
    ),
    ALL_BLOCKS_CLEARED: (frozenset(), frozenset()),
}

EVENT_LIMITATIONS = (
    "vllm_runtime_identity_not_attested",
    "event_not_bound_to_audited_request",
)
STORED_LIMITATIONS = ("block_stored_also_reports_prefix_cache_reuse",)
UINT64_HASH_LIMITATION = "block_hash_truncated_to_uint64"
UNKNOWN_TYPE_LIMITATION = "event_type_not_in_pinned_vllm_schema"
UNKNOWN_FIELD_LIMITATION = "event_has_fields_not_in_pinned_vllm_schema"
CAPTURE_LIMITATIONS = (
    "KV events are engine attested by an unattested vLLM process; they are "
    "linked evidence and never claim eligible",
    "BlockStored is emitted both for newly cached blocks and for prefix cache "
    "reuse with the same shape, so it does not distinguish a store from a hit",
    "events carry no request id, so they cannot be bound to an audited request",
    "uint64 block hashes are the low 64 bits of the engine hash and may collide",
    "ZeroMQ PUB drops messages past the high water mark; sequence gaps record "
    "losses that replay did not fill",
)


class MsgpackDecodeError(ValueError):
    """Bytes are not a msgpack value in the subset vLLM publishes."""


class VLLMKVEventError(ValueError):
    """A frame or event does not match the pinned vLLM KV event schema."""


class _MsgpackReader:
    def __init__(self, data: bytes, max_depth: int) -> None:
        self.data = data
        self.offset = 0
        self.max_depth = max_depth

    def take(self, size: int) -> bytes:
        end = self.offset + size
        if end > len(self.data):
            raise MsgpackDecodeError("truncated msgpack value")
        chunk = self.data[self.offset : end]
        self.offset = end
        return chunk

    def uint(self, size: int) -> int:
        return int.from_bytes(self.take(size), "big")

    def length(self, size: int, per_item: int) -> int:
        count = self.uint(size)
        if count * per_item > len(self.data) - self.offset:
            raise MsgpackDecodeError("msgpack container is longer than its input")
        return count

    def value(self, depth: int) -> Any:
        if depth > self.max_depth:
            raise MsgpackDecodeError("msgpack value is nested too deeply")
        code = self.take(1)[0]
        if code <= 0x7F:
            return code
        if code >= 0xE0:
            return code - 0x100
        if 0x80 <= code <= 0x8F:
            return self.mapping(code & 0x0F, depth)
        if 0x90 <= code <= 0x9F:
            return self.array(code & 0x0F, depth)
        if 0xA0 <= code <= 0xBF:
            return self.text(code & 0x1F)
        if code == 0xC0:
            return None
        if code == 0xC2:
            return False
        if code == 0xC3:
            return True
        if code in (0xC4, 0xC5, 0xC6):
            return self.take(self.length({0xC4: 1, 0xC5: 2, 0xC6: 4}[code], 1))
        if code == 0xCA:
            return float(struct.unpack(">f", self.take(4))[0])
        if code == 0xCB:
            return float(struct.unpack(">d", self.take(8))[0])
        if 0xCC <= code <= 0xCF:
            return self.uint(1 << (code - 0xCC))
        if 0xD0 <= code <= 0xD3:
            return int.from_bytes(self.take(1 << (code - 0xD0)), "big", signed=True)
        if code in (0xD9, 0xDA, 0xDB):
            return self.text(self.length({0xD9: 1, 0xDA: 2, 0xDB: 4}[code], 1))
        if code in (0xDC, 0xDD):
            return self.array(self.length(2 if code == 0xDC else 4, 1), depth)
        if code in (0xDE, 0xDF):
            return self.mapping(self.length(2 if code == 0xDE else 4, 2), depth)
        raise MsgpackDecodeError(
            f"msgpack type 0x{code:02x} is not used by the vLLM KV event schema"
        )

    def text(self, size: int) -> str:
        try:
            return self.take(size).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MsgpackDecodeError("msgpack str is not valid UTF-8") from exc

    def array(self, count: int, depth: int) -> list[Any]:
        return [self.value(depth + 1) for _ in range(count)]

    def mapping(self, count: int, depth: int) -> dict[Any, Any]:
        result: dict[Any, Any] = {}
        for _ in range(count):
            key = self.value(depth + 1)
            if isinstance(key, list | dict):
                raise MsgpackDecodeError("msgpack map key must be a scalar")
            if key in result:
                raise MsgpackDecodeError(f"duplicate msgpack map key {key!r}")
            result[key] = self.value(depth + 1)
        return result


def decode_msgpack(data: bytes, *, max_depth: int = 32) -> Any:
    """Decode one msgpack value: nil, bool, int, float, str, bin, array, map."""

    if not isinstance(data, bytes | bytearray | memoryview):
        raise MsgpackDecodeError("msgpack input must be bytes")
    reader = _MsgpackReader(bytes(data), max_depth)
    value = reader.value(0)
    if reader.offset != len(reader.data):
        raise MsgpackDecodeError("trailing bytes after msgpack value")
    return value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _int_list(value: Any, name: str) -> list[int]:
    if not isinstance(value, list) or not all(_is_int(item) for item in value):
        raise VLLMKVEventError(f"{name} must be a list of integers")
    return value


def _optional_str(event: dict[str, Any], key: str, name: str) -> str | None:
    value = event.get(key)
    if value is not None and not isinstance(value, str):
        raise VLLMKVEventError(f"{name}.{key} must be a string or null")
    return value


def _optional_int(event: dict[str, Any], key: str, name: str) -> int | None:
    value = event.get(key)
    if value is not None and not _is_int(value):
        raise VLLMKVEventError(f"{name}.{key} must be an integer or null")
    return value


def _hash_kind(value: Any, name: str) -> str:
    if _is_int(value):
        if not 0 <= value <= UINT64_MAX:
            raise VLLMKVEventError(f"{name} integer hash is outside uint64")
        return "uint64"
    if isinstance(value, bytes):
        if not value:
            raise VLLMKVEventError(f"{name} bytes hash is empty")
        return "bytes"
    raise VLLMKVEventError(f"{name} must be a uint64 or bytes hash")


def _hash_representation(event: dict[str, Any], name: str) -> str:
    hashes = event["block_hashes"]
    if not isinstance(hashes, list):
        raise VLLMKVEventError(f"{name}.block_hashes must be a list")
    kinds = {_hash_kind(item, f"{name}.block_hashes") for item in hashes}
    parent = event.get("parent_block_hash")
    if parent is not None:
        kinds.add(_hash_kind(parent, f"{name}.parent_block_hash"))
    if len(kinds) > 1:
        raise VLLMKVEventError(f"{name} mixes uint64 and bytes block hashes")
    return next(iter(kinds), "none")


@dataclass(frozen=True)
class KVEventObservation:
    """One normalized event plus metadata kept out of ``CacheEventRecord``."""

    record: CacheEventRecord
    known_type: bool
    unknown_fields: tuple[str, ...]
    hash_representation: str | None
    locality: str | None
    kv_cache_spec_kind: str | None


@dataclass(frozen=True)
class KVEventBatchObservation:
    sequence: int
    timestamp: float
    data_parallel_rank: int | None
    payload_sha256: str
    events: tuple[KVEventObservation, ...]


def composite_sequence(batch_sequence: int, ordinal: int) -> int:
    """Order events across batches without aliasing events inside one batch."""

    if not 0 <= ordinal < (1 << SEQUENCE_BITS):
        raise VLLMKVEventError("too many events in one batch")
    return (batch_sequence << SEQUENCE_BITS) | ordinal


def normalize_event(
    value: Any, *, sequence: int, strict: bool = False
) -> KVEventObservation:
    """Validate one decoded event and reduce it to privacy-safe counts.

    Token ids, block hashes, LoRA names, extra keys and session ids are read for
    validation only and are never copied into the record.
    """

    try:
        return _normalize_event(value, sequence=sequence, strict=strict)
    except SchemaValidationError as exc:
        raise VLLMKVEventError(str(exc)) from exc


def _normalize_event(value: Any, *, sequence: int, strict: bool) -> KVEventObservation:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise VLLMKVEventError("event must be a map with string keys")
    event_type = value.get("type")
    if not isinstance(event_type, str) or not event_type.strip():
        raise VLLMKVEventError("event is missing its 'type' tag")
    name = event_type
    fields = set(value) - {"type"}
    limitations = list(EVENT_LIMITATIONS)
    if event_type not in _EVENT_FIELDS:
        if strict:
            raise VLLMKVEventError(f"unknown vLLM KV event type {event_type!r}")
        limitations.append(UNKNOWN_TYPE_LIMITATION)
        return KVEventObservation(
            record=CacheEventRecord(
                sequence=sequence,
                event_type=event_type,
                basis=EvidenceBasis.ENGINE_ATTESTED,
                limitations=tuple(limitations),
            ),
            known_type=False,
            unknown_fields=tuple(sorted(fields)),
            hash_representation=None,
            locality=None,
            kv_cache_spec_kind=None,
        )
    required, optional = _EVENT_FIELDS[event_type]
    missing = required - fields
    if missing:
        raise VLLMKVEventError(f"{name} is missing fields {sorted(missing)}")
    unknown = tuple(sorted(fields - required - optional))
    if unknown:
        if strict:
            raise VLLMKVEventError(f"{name} has unknown fields {list(unknown)}")
        limitations.append(UNKNOWN_FIELD_LIMITATION)

    medium = _optional_str(value, "medium", name)
    group_index = _optional_int(value, "group_idx", name)
    if group_index is not None and group_index < 0:
        raise VLLMKVEventError(f"{name}.group_idx must not be negative")
    locality = _optional_str(value, "locality", name)
    _optional_str(value, "ownership", name)
    token_count: int | None = None
    block_count: int | None = None
    representation: str | None = None
    spec_kind: str | None = None

    if event_type in (BLOCK_STORED, BLOCK_REMOVED):
        representation = _hash_representation(value, name)
        block_count = len(value["block_hashes"])
        if representation == "uint64":
            limitations.append(UINT64_HASH_LIMITATION)
    if event_type == BLOCK_STORED:
        token_count = len(_int_list(value["token_ids"], f"{name}.token_ids"))
        block_size = value["block_size"]
        if not _is_int(block_size) or block_size <= 0:
            raise VLLMKVEventError(f"{name}.block_size must be a positive integer")
        _optional_int(value, "lora_id", name)
        _optional_str(value, "lora_name", name)
        spec_kind = _optional_str(value, "kv_cache_spec_kind", name)
        _optional_int(value, "kv_cache_spec_sliding_window", name)
        _optional_str(value, "session_id", name)
        extra_keys = value.get("extra_keys")
        if extra_keys is not None and (
            not isinstance(extra_keys, list) or len(extra_keys) != block_count
        ):
            raise VLLMKVEventError(f"{name}.extra_keys must match block_hashes")
        lookahead = value.get("lookahead_token_ids")
        if lookahead is not None:
            if not isinstance(lookahead, list) or len(lookahead) != block_count:
                raise VLLMKVEventError(
                    f"{name}.lookahead_token_ids must match block_hashes"
                )
            for item in lookahead:
                _int_list(item, f"{name}.lookahead_token_ids")
        limitations.extend(STORED_LIMITATIONS)

    return KVEventObservation(
        record=CacheEventRecord(
            sequence=sequence,
            event_type=event_type,
            basis=EvidenceBasis.ENGINE_ATTESTED,
            token_count=token_count,
            block_count=block_count,
            medium=medium,
            group_index=group_index,
            limitations=tuple(limitations),
        ),
        known_type=True,
        unknown_fields=unknown,
        hash_representation=representation,
        locality=locality,
        kv_cache_spec_kind=spec_kind,
    )


def decode_event_batch(
    payload: bytes, *, sequence: int, strict: bool = False
) -> KVEventBatchObservation:
    """Decode one ``KVEventBatch`` payload published with ``sequence``."""

    try:
        value = decode_msgpack(payload)
    except MsgpackDecodeError as exc:
        raise VLLMKVEventError(f"batch {sequence}: {exc}") from exc
    if not isinstance(value, list) or len(value) not in (2, 3):
        raise VLLMKVEventError(
            f"batch {sequence}: KVEventBatch must be [ts, events, dp_rank?]"
        )
    timestamp = value[0]
    if not isinstance(timestamp, int | float) or isinstance(timestamp, bool):
        raise VLLMKVEventError(f"batch {sequence}: ts must be a number")
    if not math.isfinite(timestamp):
        raise VLLMKVEventError(f"batch {sequence}: ts must be finite")
    events = value[1]
    if not isinstance(events, list):
        raise VLLMKVEventError(f"batch {sequence}: events must be a list")
    rank = value[2] if len(value) == 3 else None
    if rank is not None and (not _is_int(rank) or rank < 0):
        raise VLLMKVEventError(f"batch {sequence}: data_parallel_rank is invalid")
    try:
        observations = tuple(
            normalize_event(
                item,
                sequence=composite_sequence(sequence, ordinal),
                strict=strict,
            )
            for ordinal, item in enumerate(events)
        )
    except VLLMKVEventError as exc:
        raise VLLMKVEventError(f"batch {sequence}: {exc}") from exc
    return KVEventBatchObservation(
        sequence=sequence,
        timestamp=float(timestamp),
        data_parallel_rank=rank,
        payload_sha256=hashlib.sha256(payload).hexdigest(),
        events=observations,
    )


def _missing_ranges(sequences: Iterable[int], start: int | None) -> list[list[int]]:
    ordered = sorted(sequences)
    if not ordered:
        return []
    gaps: list[list[int]] = []
    expected = ordered[0] if start is None else min(start, ordered[0])
    for value in ordered:
        if value > expected:
            gaps.append([expected, value - 1])
        expected = value + 1
    return gaps


def _jsonl_line(value: dict[str, Any]) -> str:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    )


def ensure_no_capture(output_dir: Path) -> None:
    existing = [name for name in KV_CAPTURE_FILES if (output_dir / name).exists()]
    if existing:
        raise ValueError(f"KV event capture already exists: {existing}")


class KVEventCapture:
    """Accumulates published frames, deduplicates them and writes evidence."""

    def __init__(
        self,
        *,
        topic: str = "",
        strict: bool = False,
        keep_frames: bool = False,
        expected_first_sequence: int | None = None,
    ) -> None:
        self.topic = topic
        self.topic_bytes = topic.encode("utf-8")
        self.strict = strict
        self.keep_frames = keep_frames
        self.expected_first_sequence = expected_first_sequence
        self.batches: dict[int, KVEventBatchObservation] = {}
        self.sources: dict[int, str] = {}
        self.frames: list[dict[str, Any]] = []
        self.duplicate_frames = 0
        self.conflicting_duplicates: list[int] = []
        self.topic_mismatches = 0
        self.malformed_frames = 0
        self.decode_errors: list[dict[str, Any]] = []
        self.replay_requests = 0
        self.replay_timeouts = 0

    @property
    def last_sequence(self) -> int | None:
        """Highest sequence seen, including batches that failed to decode."""

        failed = (item["sequence"] for item in self.decode_errors)
        return max((*self.batches, *failed), default=None)

    def frame_sequence(self, frames: Sequence[bytes]) -> int | None:
        """Return the sequence of a well formed frame on our exact topic."""

        if len(frames) != 3 or len(frames[1]) != 8:
            return None
        if bytes(frames[0]) != self.topic_bytes:
            return None
        return int.from_bytes(frames[1], "big")

    def add_frames(self, frames: Sequence[bytes], *, source: str) -> int | None:
        """Record one ``(topic, seq, payload)`` message. Returns its sequence."""

        frames = [bytes(frame) for frame in frames]
        if len(frames) != 3 or len(frames[1]) != 8:
            if self.strict:
                raise VLLMKVEventError("frame is not (topic, 8 byte seq, payload)")
            self.malformed_frames += 1
            return None
        if frames[0] != self.topic_bytes:
            # ZeroMQ SUBSCRIBE matches by prefix; keep only the exact topic.
            self.topic_mismatches += 1
            return None
        sequence = int.from_bytes(frames[1], "big")
        if self.keep_frames:
            self.frames.append(
                {
                    "source": source,
                    "frames_b64": [
                        base64.b64encode(frame).decode("ascii") for frame in frames
                    ],
                }
            )
        digest = hashlib.sha256(frames[2]).hexdigest()
        if sequence in self.batches:
            self.duplicate_frames += 1
            if self.batches[sequence].payload_sha256 != digest:
                if self.strict:
                    raise VLLMKVEventError(f"batch {sequence} was replayed differently")
                self.conflicting_duplicates.append(sequence)
            return sequence
        try:
            batch = decode_event_batch(frames[2], sequence=sequence, strict=self.strict)
        except VLLMKVEventError as exc:
            if self.strict:
                raise
            self.decode_errors.append({"sequence": sequence, "error": str(exc)})
            return None
        self.batches[sequence] = batch
        self.sources[sequence] = source
        return sequence

    def summary(self) -> dict[str, Any]:
        events = [event for batch in self.batches.values() for event in batch.events]
        by_type = Counter(event.record.event_type for event in events)
        stored = [e for e in events if e.record.event_type == BLOCK_STORED]
        removed = [e for e in events if e.record.event_type == BLOCK_REMOVED]
        decoded = set(self.batches) | {item["sequence"] for item in self.decode_errors}
        return {
            "batches": len(self.batches),
            "batches_by_source": dict(sorted(Counter(self.sources.values()).items())),
            "events": len(events),
            "events_by_type": dict(sorted(by_type.items())),
            "unknown_event_types": sorted(
                {e.record.event_type for e in events if not e.known_type}
            ),
            "unknown_fields": sorted(
                {f for e in events if e.known_type for f in e.unknown_fields}
            ),
            "blocks_stored": sum(e.record.block_count or 0 for e in stored),
            "tokens_stored": sum(e.record.token_count or 0 for e in stored),
            "blocks_removed": sum(e.record.block_count or 0 for e in removed),
            "media": sorted({e.record.medium for e in events if e.record.medium}),
            "localities": sorted({e.locality for e in events if e.locality}),
            "kv_cache_spec_kinds": sorted(
                {e.kv_cache_spec_kind for e in events if e.kv_cache_spec_kind}
            ),
            "group_indices": sorted(
                {
                    e.record.group_index
                    for e in events
                    if e.record.group_index is not None
                }
            ),
            "hash_representations": sorted(
                {
                    e.hash_representation
                    for e in events
                    if e.hash_representation not in (None, "none")
                }
            ),
            "data_parallel_ranks": sorted(
                {
                    b.data_parallel_rank
                    for b in self.batches.values()
                    if b.data_parallel_rank is not None
                }
            ),
            "first_sequence": min(self.batches, default=None),
            "last_sequence": self.last_sequence,
            "sequence_gaps": _missing_ranges(decoded, self.expected_first_sequence),
            "duplicate_frames": self.duplicate_frames,
            "conflicting_duplicates": sorted(set(self.conflicting_duplicates)),
            "topic_mismatches": self.topic_mismatches,
            "malformed_frames": self.malformed_frames,
            "decode_errors": self.decode_errors,
            "replay_requests": self.replay_requests,
            "replay_timeouts": self.replay_timeouts,
        }

    def write(
        self, output_dir: Path, *, source: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Write records, batches, an optional raw frame log and the summary."""

        ensure_no_capture(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        ordered = [self.batches[key] for key in sorted(self.batches)]
        files: dict[str, str] = {}

        def emit(name: str, lines: Iterable[dict[str, Any]]) -> None:
            text = "".join(_jsonl_line(line) for line in lines)
            (output_dir / name).write_text(text, encoding="utf-8")
            files[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()

        emit(
            EVENTS_FILE,
            (event.record.to_dict() for batch in ordered for event in batch.events),
        )
        emit(
            BATCHES_FILE,
            (
                {
                    "sequence": batch.sequence,
                    "source": self.sources[batch.sequence],
                    "timestamp": batch.timestamp,
                    "data_parallel_rank": batch.data_parallel_rank,
                    "event_count": len(batch.events),
                    "payload_sha256": batch.payload_sha256,
                }
                for batch in ordered
            ),
        )
        if self.keep_frames:
            emit(FRAMES_FILE, self.frames)
        summary = {
            "schema_version": KV_CAPTURE_SCHEMA_VERSION,
            "kind": KV_CAPTURE_KIND,
            "evidence_basis": EvidenceBasis.ENGINE_ATTESTED.value,
            "claim_eligible": False,
            "vllm_commit": VLLM_KV_EVENTS_COMMIT,
            "vllm_sources": list(VLLM_KV_EVENT_SOURCES),
            "topic": self.topic,
            "strict": self.strict,
            "contains_token_ids": self.keep_frames,
            "source": source or {},
            "counts": self.summary(),
            "files": files,
            "limitations": list(CAPTURE_LIMITATIONS),
        }
        (output_dir / SUMMARY_FILE).write_text(
            canonical_json(summary), encoding="utf-8"
        )
        return summary


def read_frames_file(path: Path) -> list[tuple[str, list[bytes]]]:
    """Read a ``vllm-kv-frames.jsonl`` log written with ``keep_frames``."""

    frames: list[tuple[str, list[bytes]]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read frames file: {exc}") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if not isinstance(item, dict) or set(item) != {"source", "frames_b64"}:
                raise ValueError("expected source and frames_b64")
            if not isinstance(item["source"], str) or not isinstance(
                item["frames_b64"], list
            ):
                raise ValueError("invalid field types")
            parts = [
                base64.b64decode(part, validate=True) for part in item["frames_b64"]
            ]
        except (ValueError, TypeError) as exc:
            raise ValueError(f"frames file line {number}: {exc}") from exc
        frames.append((item["source"], parts))
    return frames


SocketFactory = Callable[[str], Any]
# libzmq ZMQ_IPV6. Enabled only for bracketed IPv6 hosts, because with it on a
# name such as localhost resolves to ::1 and misses vLLM's IPv4-only publisher.
ZMQ_IPV6 = 42


def _attach(sock: Any, endpoint: str, *, bind: bool) -> None:
    if endpoint.startswith("tcp://["):
        sock.setsockopt(ZMQ_IPV6, 1)
    if bind:
        sock.bind(endpoint)
    else:
        sock.connect(endpoint)


def validate_endpoint(endpoint: str, *, bind: bool) -> str:
    scheme, separator, rest = endpoint.partition("://")
    if not separator or scheme not in {"tcp", "ipc", "inproc"} or not rest:
        raise ValueError(f"unsupported ZeroMQ endpoint: {endpoint!r}")
    if scheme != "tcp":
        return endpoint
    host, colon, port = rest.rpartition(":")
    if not colon or not host or not port:
        raise ValueError(f"tcp endpoint needs a host and port: {endpoint!r}")
    if not bind and host in {"*", "::", "[::]"}:
        raise ValueError(
            "cannot connect to a wildcard endpoint; use the publisher host, for "
            "example tcp://127.0.0.1:5557"
        )
    return endpoint


class ZmqSocketFactory:
    """Creates pyzmq sockets. pyzmq is imported here and nowhere else."""

    def __init__(self) -> None:
        try:
            import zmq
        except ImportError as exc:
            raise RuntimeError(
                "vLLM KV event capture needs pyzmq: pip install pyzmq"
            ) from exc
        self._zmq = zmq
        self._context = zmq.Context()

    def __call__(self, kind: str) -> Any:
        return self._context.socket(getattr(self._zmq, kind))

    def close(self) -> None:
        self._context.term()


class KVEventSubscriber:
    """Subscribes to a vLLM ``ZmqEventPublisher`` and feeds a capture.

    Missing sequences are requested from the replay endpoint, when one is
    given, through a DEALER socket because the ROUTER answers one request with
    many messages.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        capture: KVEventCapture,
        replay_endpoint: str | None = None,
        bind: bool = False,
        socket_factory: SocketFactory | None = None,
        replay_timeout_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.endpoint = validate_endpoint(endpoint, bind=bind)
        self.replay_endpoint = (
            None
            if replay_endpoint is None
            else validate_endpoint(replay_endpoint, bind=False)
        )
        self.capture = capture
        self.bind = bind
        self._factory = socket_factory
        self.replay_timeout_s = replay_timeout_s
        self.clock = clock
        self._dealer: Any = None

    def _replay(self, factory: SocketFactory, start: int) -> None:
        if self.replay_endpoint is None:
            raise ValueError("replay needs a replay endpoint")
        if self._dealer is None:
            self._dealer = factory("DEALER")
            _attach(self._dealer, self.replay_endpoint, bind=False)
        self.capture.replay_requests += 1
        self._dealer.send_multipart([b"", start.to_bytes(8, "big")])
        deadline = self.clock() + self.replay_timeout_s
        while True:
            remaining_ms = int((deadline - self.clock()) * 1000)
            if remaining_ms <= 0 or not self._dealer.poll(remaining_ms):
                self.capture.replay_timeouts += 1
                # Drop the stale DEALER so late replies are not read as new ones.
                self._dealer.close(linger=0)
                self._dealer = None
                return
            frames = self._dealer.recv_multipart()
            if len(frames) == 4 and frames[0] == b"" and frames[2] == END_SEQ:
                return
            if len(frames) >= 1 and frames[0] == b"":
                self.capture.add_frames(frames[1:], source="replay")
            else:
                self.capture.add_frames(frames, source="replay")

    def run(
        self,
        *,
        duration_s: float,
        max_batches: int | None = None,
        replay_from: int | None = None,
        poll_ms: int = 100,
    ) -> None:
        if duration_s <= 0:
            raise ValueError("duration must be positive")
        if replay_from is not None and self.replay_endpoint is None:
            raise ValueError("replay_from needs a replay endpoint")
        owned = None
        factory = self._factory
        if factory is None:
            owned = ZmqSocketFactory()
            factory = owned
        sub = factory("SUB")
        try:
            sub.subscribe(self.capture.topic_bytes)
            _attach(sub, self.endpoint, bind=self.bind)
            if replay_from is not None:
                self._replay(factory, replay_from)
            deadline = self.clock() + duration_s
            while max_batches is None or len(self.capture.batches) < max_batches:
                remaining_ms = int((deadline - self.clock()) * 1000)
                if remaining_ms <= 0:
                    break
                if not sub.poll(min(poll_ms, remaining_ms)):
                    continue
                frames = sub.recv_multipart()
                sequence = self.capture.frame_sequence(frames)
                last = self.capture.last_sequence
                if (
                    self.replay_endpoint is not None
                    and sequence is not None
                    and last is not None
                    and sequence > last + 1
                ):
                    self._replay(factory, last + 1)
                self.capture.add_frames(frames, source="live")
        finally:
            sub.close(linger=0)
            if self._dealer is not None:
                self._dealer.close(linger=0)
                self._dealer = None
            if owned is not None:
                owned.close()
