from __future__ import annotations

import base64
import json
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from llmtracefx.cache_audit import cli
from llmtracefx.cache_audit.linked_evidence import (
    LINKED_EVIDENCE_INDEX,
    LinkedEvidenceError,
    verify_linked_evidence,
    write_linked_evidence_index,
)
from llmtracefx.cache_audit.schema import CacheEventRecord
from llmtracefx.cache_audit.vllm_events import (
    END_SEQ,
    EVENTS_FILE,
    FRAMES_FILE,
    SUMMARY_FILE,
    ZMQ_IPV6,
    KVEventCapture,
    KVEventSubscriber,
    MsgpackDecodeError,
    VLLMKVEventError,
    decode_event_batch,
    decode_msgpack,
    read_frames_file,
)
from llmtracefx.cache_audit.vllm_profiler import (
    PROFILE_CAPTURE_FILE,
    capture_profiler_artifacts,
)

# Encoded by msgspec.msgpack.Encoder from the KVEventBatch, BlockStored,
# BlockRemoved and AllBlocksCleared structs at vLLM commit 1ae1b648
# (vllm/distributed/kv_events.py L31-L149). Batch one: uint64 hashes, dp rank 0,
# session_id set, the other optional fields omitted as defaults.
MSGSPEC_UINT64_BATCH = bytes.fromhex(
    "93cb41d954fc4020000093de000aa474797065ab426c6f636b53746f726564ac626c6f63"
    "6b5f68617368657392cf18191a1b1c1d1e1f07b1706172656e745f626c6f636b5f686173"
    "68c0a9746f6b656e5f696473980102030405060708aa626c6f636b5f73697a6504a76c6f"
    "72615f6964c0a66d656469756da3475055a96c6f72615f6e616d65c0a967726f75705f69"
    "647800aa73657373696f6e5f6964a17383a474797065ac426c6f636b52656d6f766564ac"
    "626c6f636b5f6861736865739107a66d656469756da347505581a474797065b0416c6c42"
    "6c6f636b73436c656172656400"
)
# Batch two: bytes hashes (VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0), LoRA name,
# extra keys and lookahead tokens, and a null dp rank written as nil.
MSGSPEC_BYTES_BATCH = bytes.fromhex(
    "93cb400000000000000091de000ba474797065ab426c6f636b53746f726564ac626c6f63"
    "6b5f68617368657391c42001010101010101010101010101010101010101010101010101"
    "01010101010101b1706172656e745f626c6f636b5f68617368c420020202020202020202"
    "0202020202020202020202020202020202020202020202a9746f6b656e5f69647392090a"
    "aa626c6f636b5f73697a6502a76c6f72615f6964c0a66d656469756da3435055a96c6f72"
    "615f6e616d65a761646170746572aa65787472615f6b6579739192a761646170746572a4"
    "73616c74b26b765f63616368655f737065635f6b696e64ae66756c6c5f617474656e7469"
    "6f6eb36c6f6f6b61686561645f746f6b656e5f69647391910bc0"
)


def _pack(value: Any) -> bytes:
    """Minimal msgpack encoder using the smallest forms, as msgspec does."""

    if value is None:
        return b"\xc0"
    if value is True:
        return b"\xc3"
    if value is False:
        return b"\xc2"
    if isinstance(value, int):
        if 0 <= value <= 0x7F:
            return bytes([value])
        if -32 <= value < 0:
            return struct.pack(">b", value)
        if value >= 0:
            for code, size in ((0xCC, 1), (0xCD, 2), (0xCE, 4), (0xCF, 8)):
                if value < 1 << (8 * size):
                    return bytes([code]) + value.to_bytes(size, "big")
        for code, size in ((0xD0, 1), (0xD1, 2), (0xD2, 4), (0xD3, 8)):
            if -(1 << (8 * size - 1)) <= value:
                return bytes([code]) + value.to_bytes(size, "big", signed=True)
        raise ValueError(value)
    if isinstance(value, float):
        return b"\xcb" + struct.pack(">d", value)
    if isinstance(value, str):
        raw = value.encode("utf-8")
        if len(raw) < 32:
            return bytes([0xA0 | len(raw)]) + raw
        return b"\xd9" + bytes([len(raw)]) + raw
    if isinstance(value, bytes):
        return b"\xc4" + bytes([len(value)]) + value
    if isinstance(value, list | tuple):
        head = (
            bytes([0x90 | len(value)])
            if len(value) < 16
            else b"\xdc" + len(value).to_bytes(2, "big")
        )
        return head + b"".join(_pack(item) for item in value)
    if isinstance(value, dict):
        head = (
            bytes([0x80 | len(value)])
            if len(value) < 16
            else b"\xde" + len(value).to_bytes(2, "big")
        )
        return head + b"".join(_pack(k) + _pack(v) for k, v in value.items())
    raise TypeError(type(value))


def _stored(hashes: list[Any], tokens: int = 4, **extra: Any) -> dict[str, Any]:
    return {
        "type": "BlockStored",
        "block_hashes": hashes,
        "parent_block_hash": None,
        "token_ids": list(range(tokens)),
        "block_size": 4,
        "lora_id": None,
        "medium": "GPU",
        "lora_name": None,
        **extra,
    }


def _batch(*events: dict[str, Any], rank: int | None = 0) -> bytes:
    return _pack([1.5, list(events), rank])


def _frame(sequence: int, payload: bytes, topic: bytes = b"") -> list[bytes]:
    return [topic, sequence.to_bytes(8, "big"), payload]


def test_decodes_real_msgspec_batches_without_leaking_private_fields() -> None:
    first = decode_event_batch(MSGSPEC_UINT64_BATCH, sequence=5)
    assert first.data_parallel_rank == 0
    assert first.timestamp == 1700000000.5
    stored, removed, cleared = (event.record for event in first.events)
    assert (stored.event_type, stored.block_count, stored.token_count) == (
        "BlockStored",
        2,
        8,
    )
    assert stored.group_index == 0 and stored.medium == "GPU"
    assert "block_hash_truncated_to_uint64" in stored.limitations
    assert "block_stored_also_reports_prefix_cache_reuse" in stored.limitations
    assert (removed.event_type, removed.block_count) == ("BlockRemoved", 1)
    assert cleared.event_type == "AllBlocksCleared"
    assert [record.sequence for record in (stored, removed, cleared)] == [
        5 << 20,
        (5 << 20) | 1,
        (5 << 20) | 2,
    ]

    second = decode_event_batch(MSGSPEC_BYTES_BATCH, sequence=6)
    assert second.data_parallel_rank is None
    (event,) = second.events
    assert event.hash_representation == "bytes"
    assert event.kv_cache_spec_kind == "full_attention"
    assert "block_hash_truncated_to_uint64" not in event.record.limitations
    serialized = json.dumps(event.record.to_dict())
    assert "adapter" not in serialized and "salt" not in serialized
    assert CacheEventRecord.from_dict(event.record.to_dict()) == event.record


@pytest.mark.parametrize(
    "value",
    [0, 127, 128, 255, 256, 65535, 65536, (1 << 32), (1 << 64) - 1, -1, -32, -33]
    + [-129, -(1 << 15) - 1, -(1 << 31) - 1, -(1 << 63)],
)
def test_msgpack_integer_forms(value: int) -> None:
    assert decode_msgpack(_pack(value)) == value


def test_msgpack_scalars_and_containers() -> None:
    value = {"a": [None, True, False, 1.25, "x" * 40, b"\x00\x01"], "b": {}}
    assert decode_msgpack(_pack(value)) == value
    assert decode_msgpack(b"\xca" + struct.pack(">f", 0.5)) == 0.5
    long = list(range(20))
    assert decode_msgpack(_pack(long)) == long


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\xd4\x01\x00", "not used"),
        (b"\x01\x02", "trailing"),
        (b"\xcd\x01", "truncated"),
        (b"\xdd\xff\xff\xff\xff", "longer than its input"),
        (b"\x82\xa1a\x01\xa1a\x02", "duplicate"),
        (b"\x81\x90\x01", "scalar"),
        (b"\xa2\xff\xfe", "UTF-8"),
        (b"\x91" * 40 + b"\x00", "deeply"),
    ],
)
def test_msgpack_rejects_inputs_outside_the_vllm_subset(
    data: bytes, message: str
) -> None:
    with pytest.raises(MsgpackDecodeError, match=message):
        decode_msgpack(data)


def test_unknown_types_and_fields_are_recorded_or_refused_in_strict_mode() -> None:
    payload = _batch(
        {"type": "BlockPinned", "block_hashes": [1]},
        _stored([1], future_field=3),
    )
    batch = decode_event_batch(payload, sequence=0)
    pinned, stored = batch.events
    assert not pinned.known_type
    assert "event_type_not_in_pinned_vllm_schema" in pinned.record.limitations
    assert stored.unknown_fields == ("future_field",)
    with pytest.raises(VLLMKVEventError, match="unknown vLLM KV event type"):
        decode_event_batch(payload, sequence=0, strict=True)
    with pytest.raises(VLLMKVEventError, match="unknown fields"):
        decode_event_batch(
            _batch(_stored([1], future_field=3)), sequence=0, strict=True
        )


@pytest.mark.parametrize(
    ("event", "message"),
    [
        ({"type": "BlockRemoved", "block_hashes": [1]}, "missing fields"),
        (_stored([1, b"\x01"]), "mixes"),
        (_stored([-1]), "outside uint64"),
        (_stored([1], extra_keys=[None, None]), "extra_keys"),
        (_stored([1], lookahead_token_ids=[[1], [2]]), "lookahead"),
        (_stored([1], block_size=0), "block_size"),
        ({**_stored([1]), "token_ids": ["x"]}, "token_ids"),
        ({"block_hashes": []}, "type"),
        ({"type": " "}, "type"),
        ({**_stored([1]), "group_idx": -1}, "group_idx"),
    ],
)
def test_malformed_known_events_are_rejected(
    event: dict[str, Any], message: str
) -> None:
    with pytest.raises(VLLMKVEventError, match=message):
        decode_event_batch(_batch(event), sequence=0)


def test_capture_filters_topic_dedupes_and_reports_gaps(tmp_path: Path) -> None:
    capture = KVEventCapture(topic="kv", keep_frames=True)
    payload = _batch(_stored([1, 2], tokens=8))
    assert capture.add_frames(_frame(0, payload, b"kv"), source="live") == 0
    assert capture.add_frames(_frame(1, payload, b"kv-other"), source="live") is None
    assert capture.add_frames([b"kv", b"short", payload], source="live") is None
    assert capture.add_frames(_frame(0, payload, b"kv"), source="replay") == 0
    changed = _batch({"type": "AllBlocksCleared"})
    capture.add_frames(_frame(0, changed, b"kv"), source="replay")
    capture.add_frames(_frame(2, b"\xc1", b"kv"), source="live")
    capture.add_frames(
        _frame(5, _batch({"type": "AllBlocksCleared"}, rank=1), b"kv"), source="live"
    )

    counts = capture.summary()
    assert counts["topic_mismatches"] == 1
    assert counts["malformed_frames"] == 1
    assert counts["duplicate_frames"] == 2
    assert counts["conflicting_duplicates"] == [0]
    assert counts["sequence_gaps"] == [[1, 1], [3, 4]]
    assert [item["sequence"] for item in counts["decode_errors"]] == [2]
    assert counts["blocks_stored"] == 2 and counts["tokens_stored"] == 8
    assert counts["data_parallel_ranks"] == [0, 1]

    summary = capture.write(tmp_path / "out", source={"mode": "test"})
    assert summary["claim_eligible"] is False
    assert summary["contains_token_ids"] is True
    lines = (tmp_path / "out" / EVENTS_FILE).read_text().splitlines()
    records = [CacheEventRecord.from_dict(json.loads(line)) for line in lines]
    assert [record.event_type for record in records] == [
        "BlockStored",
        "AllBlocksCleared",
    ]
    with pytest.raises(ValueError, match="already exists"):
        capture.write(tmp_path / "out")

    replayed = KVEventCapture(topic="kv")
    for origin, frames in read_frames_file(tmp_path / "out" / FRAMES_FILE):
        replayed.add_frames(frames, source=origin)
    assert replayed.summary()["events_by_type"] == counts["events_by_type"]


def test_schema_rejections_are_decode_errors_in_lenient_capture() -> None:
    capture = KVEventCapture()
    bad = _batch({"type": "BlockRemoved", "block_hashes": [1], "group_idx": -1})
    capture.add_frames(_frame(0, bad), source="live")
    capture.add_frames(_frame(1, _batch({"type": "AllBlocksCleared"})), source="live")
    counts = capture.summary()
    assert [item["sequence"] for item in counts["decode_errors"]] == [0]
    assert counts["events_by_type"] == {"AllBlocksCleared": 1}


def test_strict_capture_refuses_bad_frames() -> None:
    capture = KVEventCapture(strict=True)
    with pytest.raises(VLLMKVEventError, match="8 byte seq"):
        capture.add_frames([b"", b"x", b""], source="live")
    with pytest.raises(VLLMKVEventError):
        capture.add_frames(_frame(0, b"\xc1"), source="live")


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _FakeSocket:
    def __init__(self, kind: str, clock: _Clock) -> None:
        self.kind = kind
        self.clock = clock
        self.inbox: list[list[bytes]] = []
        self.sent: list[list[bytes]] = []
        self.calls: list[tuple[str, Any]] = []
        self.on_send: Callable[[list[bytes]], list[list[bytes]]] | None = None
        self.closed = False

    def subscribe(self, topic: bytes) -> None:
        self.calls.append(("subscribe", topic))

    def connect(self, endpoint: str) -> None:
        self.calls.append(("connect", endpoint))

    def setsockopt(self, option: int, value: int) -> None:
        self.calls.append(("setsockopt", (option, value)))

    def bind(self, endpoint: str) -> None:
        self.calls.append(("bind", endpoint))

    def poll(self, timeout_ms: int) -> int:
        if self.inbox:
            return 1
        self.clock.now += timeout_ms / 1000
        return 0

    def recv_multipart(self) -> list[bytes]:
        return self.inbox.pop(0)

    def send_multipart(self, frames: list[bytes]) -> None:
        self.sent.append(list(frames))
        if self.on_send is not None:
            self.inbox.extend(self.on_send(list(frames)))

    def close(self, linger: int = 0) -> None:
        self.closed = True


def _factory(
    clock: _Clock, sockets: dict[str, _FakeSocket]
) -> Callable[[str], _FakeSocket]:
    def create(kind: str) -> _FakeSocket:
        socket = sockets.setdefault(kind, _FakeSocket(kind, clock))
        socket.closed = False
        return socket

    return create


def test_subscriber_fills_gaps_through_replay_dealer() -> None:
    clock = _Clock()
    sockets = {"SUB": _FakeSocket("SUB", clock), "DEALER": _FakeSocket("DEALER", clock)}
    payloads = {seq: _batch(_stored([seq + 10])) for seq in range(4)}
    sockets["SUB"].inbox = [_frame(0, payloads[0]), _frame(3, payloads[3])]

    def router(request: list[bytes]) -> list[list[bytes]]:
        start = int.from_bytes(request[1], "big")
        replies = [[b"", *_frame(seq, payloads[seq])] for seq in range(start, 4)]
        return [*replies, [b"", b"", END_SEQ, b""]]

    sockets["DEALER"].on_send = router
    capture = KVEventCapture()
    KVEventSubscriber(
        endpoint="tcp://127.0.0.1:5557",
        replay_endpoint="tcp://127.0.0.1:5558",
        capture=capture,
        socket_factory=_factory(clock, sockets),
        clock=clock,
    ).run(duration_s=1.0)

    assert sockets["SUB"].calls == [
        ("subscribe", b""),
        ("connect", "tcp://127.0.0.1:5557"),
    ]
    assert sockets["DEALER"].sent == [[b"", (1).to_bytes(8, "big")]]
    counts = capture.summary()
    assert counts["sequence_gaps"] == []
    assert counts["batches_by_source"] == {"live": 1, "replay": 3}
    assert counts["duplicate_frames"] == 1
    assert sockets["SUB"].closed and sockets["DEALER"].closed


def test_subscriber_replay_from_timeout_and_bind() -> None:
    clock = _Clock()
    sockets = {"SUB": _FakeSocket("SUB", clock), "DEALER": _FakeSocket("DEALER", clock)}
    sockets["SUB"].inbox = [_frame(4, _batch({"type": "AllBlocksCleared"}))]
    capture = KVEventCapture(expected_first_sequence=2)
    KVEventSubscriber(
        endpoint="tcp://*:5557",
        replay_endpoint="tcp://[::1]:5558",
        bind=True,
        capture=capture,
        socket_factory=_factory(clock, sockets),
        replay_timeout_s=0.5,
        clock=clock,
    ).run(duration_s=2.0, max_batches=1, replay_from=2)
    assert sockets["SUB"].calls[1] == ("bind", "tcp://*:5557")
    assert sockets["DEALER"].calls[:2] == [
        ("setsockopt", (ZMQ_IPV6, 1)),
        ("connect", "tcp://[::1]:5558"),
    ]
    counts = capture.summary()
    assert counts["replay_requests"] == 1 and counts["replay_timeouts"] == 1
    assert counts["sequence_gaps"] == [[2, 3]]


def test_subscriber_rejects_bad_endpoints() -> None:
    capture = KVEventCapture()
    with pytest.raises(ValueError, match="wildcard"):
        KVEventSubscriber(endpoint="tcp://*:5557", capture=capture)
    with pytest.raises(ValueError, match="unsupported"):
        KVEventSubscriber(endpoint="http://localhost:5557", capture=capture)
    with pytest.raises(ValueError, match="wildcard"):
        KVEventSubscriber(endpoint="tcp://[::]:5557", capture=capture)
    with pytest.raises(ValueError, match="host and port"):
        KVEventSubscriber(endpoint="tcp://localhost", capture=capture)
    for endpoint in ("tcp://[::1]:5557", "tcp://[2001:db8::5]:5557"):
        KVEventSubscriber(endpoint=endpoint, replay_endpoint=endpoint, capture=capture)


def test_subscriber_needs_pyzmq_only_when_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "zmq", None)
    subscriber = KVEventSubscriber(
        endpoint="tcp://127.0.0.1:5557", capture=KVEventCapture()
    )
    with pytest.raises(RuntimeError, match="pip install pyzmq"):
        subscriber.run(duration_s=0.1)


def test_real_zmq_loopback_round_trip(tmp_path: Path) -> None:
    zmq = pytest.importorskip("zmq")
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    # IPv4 only wildcard bind, like vLLM's default tcp://*:5557.
    port = publisher.bind_to_random_port("tcp://*")
    assert zmq.IPV6 == ZMQ_IPV6
    try:
        import threading
        import time

        def publish() -> None:
            for seq in range(50):
                publisher.send_multipart(_frame(seq, MSGSPEC_UINT64_BATCH, b"kv"))
                time.sleep(0.02)

        thread = threading.Thread(target=publish)
        thread.start()
        capture = KVEventCapture(topic="kv")
        KVEventSubscriber(endpoint=f"tcp://localhost:{port}", capture=capture).run(
            duration_s=5.0, max_batches=3
        )
        thread.join()
    finally:
        publisher.close(linger=0)
        context.term()
    assert len(capture.batches) >= 3


def test_real_zmq_replay_router() -> None:
    zmq = pytest.importorskip("zmq")
    import threading

    context = zmq.Context()
    router = context.socket(zmq.ROUTER)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    buffer = [(seq, _batch(_stored([seq + 1]))) for seq in range(3)]

    def serve() -> None:
        # Mirrors ZmqEventPublisher._service_replay at vLLM 1ae1b648 L514-L532.
        if not router.poll(5000):
            return
        client_id, _, start = router.recv_multipart()
        for seq, buf in buffer:
            if seq >= int.from_bytes(start, "big"):
                router.send_multipart(
                    (client_id, b"", b"", seq.to_bytes(8, "big"), buf)
                )
        router.send_multipart((client_id, b"", b"", END_SEQ, b""))

    thread = threading.Thread(target=serve)
    thread.start()
    sub_endpoint = "inproc://no-live-publisher"
    try:
        capture = KVEventCapture(expected_first_sequence=1)
        KVEventSubscriber(
            endpoint=sub_endpoint,
            replay_endpoint=f"tcp://127.0.0.1:{port}",
            capture=capture,
        ).run(duration_s=0.5, replay_from=1)
        thread.join()
    finally:
        router.close(linger=0)
        context.term()
    counts = capture.summary()
    assert sorted(capture.batches) == [1, 2]
    assert counts["replay_timeouts"] == 0 and counts["sequence_gaps"] == []


def _invoke(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> dict:
    with pytest.raises(SystemExit) as raised:
        cli.main(arguments)
    assert raised.value.code == 0
    return json.loads(capsys.readouterr().out)


def _invoke_error(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> dict:
    with pytest.raises(SystemExit) as raised:
        cli.main(arguments)
    assert raised.value.code == 2
    return json.loads(capsys.readouterr().out)


def _frames_file(path: Path) -> Path:
    lines = [
        {
            "source": "live",
            "frames_b64": [
                base64.b64encode(part).decode() for part in _frame(seq, payload)
            ],
        }
        for seq, payload in ((0, MSGSPEC_UINT64_BATCH), (1, MSGSPEC_BYTES_BATCH))
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def test_cli_decode_links_to_a_verified_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle = tmp_path / "bundle"
    _invoke(["run", "--backend", "reference", "--output-dir", str(bundle)], capsys)
    frames = _frames_file(tmp_path / "frames.jsonl")
    evidence = tmp_path / "evidence"
    result = _invoke(
        [
            "vllm-kv-decode",
            "--frames",
            str(frames),
            "--output-dir",
            str(evidence),
            "--bundle",
            str(bundle),
        ],
        capsys,
    )
    assert result["batches"] == 2 and result["claim_eligible"] is False
    assert result["events_by_type"] == {
        "AllBlocksCleared": 1,
        "BlockRemoved": 1,
        "BlockStored": 2,
    }
    assert len(result["bundle"]["audit_manifest_sha256"]) == 64
    summary = json.loads((evidence / SUMMARY_FILE).read_text())
    assert summary["counts"]["hash_representations"] == ["bytes", "uint64"]

    verified = _invoke(
        ["verify-linked-evidence", str(evidence), "--bundle", str(bundle)], capsys
    )
    assert verified["verified"] is True and verified["bundle_verified"] is True
    _invoke(["verify", str(bundle)], capsys)

    other = tmp_path / "other-bundle"
    _invoke(
        ["run", "--backend", "reference", "--output-dir", str(other), "--seed", "1"],
        capsys,
    )
    error = _invoke_error(
        ["verify-linked-evidence", str(evidence), "--bundle", str(other)], capsys
    )
    assert "another bundle" in error["error"]

    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "a.txt").write_text("a")
    write_linked_evidence_index(linked, bundle=bundle)
    decode = ["vllm-kv-decode", "--frames", str(frames), "--output-dir", str(linked)]
    error = _invoke_error([*decode, "--bundle", str(other)], capsys)
    assert "different bundle" in error["error"]
    assert not (linked / EVENTS_FILE).exists()
    (linked / "a.txt").write_text("b")
    error = _invoke_error(decode, capsys)
    assert "no longer matches" in error["error"]
    assert not (linked / EVENTS_FILE).exists()

    (evidence / EVENTS_FILE).write_text("tampered\n")
    error = _invoke_error(["verify-linked-evidence", str(evidence)], capsys)
    assert "files changed" in error["error"]

    error = _invoke_error(
        [
            "vllm-kv-decode",
            "--frames",
            str(frames),
            "--output-dir",
            str(bundle / "evidence"),
            "--bundle",
            str(bundle),
        ],
        capsys,
    )
    assert "outside the bundle" in error["error"]


def test_cli_record_reports_missing_pyzmq(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "zmq", None)
    error = _invoke_error(
        [
            "vllm-kv-record",
            "--endpoint",
            "tcp://127.0.0.1:5557",
            "--duration",
            "0.1",
            "--output-dir",
            str(tmp_path / "out"),
        ],
        capsys,
    )
    assert "pyzmq" in error["error"]


def test_linked_index_refuses_relinking_and_symlinks(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "a.txt").write_text("a")
    write_linked_evidence_index(evidence)
    index = json.loads((evidence / LINKED_EVIDENCE_INDEX).read_text())
    assert index["bundle"] is None and index["files"][0]["path"] == "a.txt"
    with pytest.raises(LinkedEvidenceError, match="not linked"):
        verify_linked_evidence(evidence, bundle=tmp_path / "missing")
    (evidence / "link").symlink_to(evidence / "a.txt")
    with pytest.raises(LinkedEvidenceError, match="symlink"):
        verify_linked_evidence(evidence)


def _poster(
    calls: list[tuple[str, bytes | None]],
    on_stop: Callable[[], None],
    status: int = 200,
) -> Callable[[str, bytes | None, float], int]:
    def post(url: str, body: bytes | None, timeout_s: float) -> int:
        calls.append((url, body))
        if url.endswith("/stop_profile"):
            on_stop()
        return status

    return post


def test_profile_session_captures_only_new_stable_artifacts(
    tmp_path: Path,
) -> None:
    profile_dir = tmp_path / "traces"
    profile_dir.mkdir()
    (profile_dir / "old_rank0.1.pt.trace.json.gz").write_bytes(b"old")
    calls: list[tuple[str, bytes | None]] = []
    clock = _Clock()
    sleeps: list[float] = []
    growing = profile_dir / "run1_rank0.2.pt.trace.json.gz"

    def on_stop() -> None:
        growing.write_bytes(b"part")
        (profile_dir / "run1_rank0.profiler_out.txt").write_text("table")
        (profile_dir / "unrelated.log").write_text("x")

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.now += seconds
        if len(sleeps) == 2:
            growing.write_bytes(b"partial+rest")

    output = tmp_path / "evidence"
    manifest = capture_profiler_artifacts(
        profile_dir=profile_dir,
        output_dir=output,
        base_url="http://127.0.0.1:8000/",
        duration_s=3.0,
        profile_prefix="run1",
        http_post=_poster(calls, on_stop),
        sleep=sleep,
        clock=clock,
    )
    assert [url for url, _ in calls] == [
        "http://127.0.0.1:8000/start_profile",
        "http://127.0.0.1:8000/stop_profile",
    ]
    assert json.loads(calls[0][1] or b"") == {"profile_prefix": "run1"}
    assert manifest["mode"] == "captured_session"
    assert [(item["path"], item["kind"]) for item in manifest["artifacts"]] == [
        ("profiler/run1_rank0.2.pt.trace.json.gz", "torch_trace"),
        ("profiler/run1_rank0.profiler_out.txt", "torch_summary"),
    ]
    assert (output / "profiler/run1_rank0.2.pt.trace.json.gz").read_bytes() == (
        b"partial+rest"
    )
    assert (output / PROFILE_CAPTURE_FILE).exists()
    index = write_linked_evidence_index(output)
    assert {item["path"] for item in index["files"]} == {
        PROFILE_CAPTURE_FILE,
        "profiler/run1_rank0.2.pt.trace.json.gz",
        "profiler/run1_rank0.profiler_out.txt",
    }


def test_profile_capture_errors(tmp_path: Path) -> None:
    profile_dir = tmp_path / "traces"
    profile_dir.mkdir()
    clock = _Clock()

    def sleep(seconds: float) -> None:
        clock.now += seconds

    with pytest.raises(RuntimeError, match="409"):
        capture_profiler_artifacts(
            profile_dir=profile_dir,
            output_dir=tmp_path / "a",
            base_url="http://127.0.0.1:8000",
            http_post=_poster([], lambda: None, status=409),
            sleep=sleep,
            clock=clock,
        )
    with pytest.raises(RuntimeError, match="no profiler artifacts"):
        capture_profiler_artifacts(
            profile_dir=profile_dir,
            output_dir=tmp_path / "b",
            base_url="http://127.0.0.1:8000",
            timeout_s=5.0,
            http_post=_poster([], lambda: None),
            sleep=sleep,
            clock=clock,
        )
    with pytest.raises(ValueError, match="profile prefix"):
        capture_profiler_artifacts(
            profile_dir=profile_dir, output_dir=tmp_path / "c", profile_prefix="_x"
        )
    with pytest.raises(ValueError, match="overlap"):
        capture_profiler_artifacts(
            profile_dir=profile_dir, output_dir=profile_dir / "evidence"
        )


def test_cli_profile_capture_links_existing_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile_dir = tmp_path / "proton_profile"
    (profile_dir / "nested").mkdir(parents=True)
    (profile_dir / "nested" / "proton_dp0_rank0_pid1_run0.hatchet").write_text("{}")
    (profile_dir / "notes.md").write_text("ignored")
    evidence = tmp_path / "evidence"
    result = _invoke(
        [
            "vllm-profile-capture",
            "--profile-dir",
            str(profile_dir),
            "--output-dir",
            str(evidence),
        ],
        capsys,
    )
    assert result == {
        "artifacts": 1,
        "bundle": None,
        "captured": True,
        "claim_eligible": False,
        "mode": "linked_existing",
    }
    assert _invoke(["verify-linked-evidence", str(evidence)], capsys)["files"] == 2
    error = _invoke_error(
        [
            "vllm-profile-capture",
            "--profile-dir",
            str(profile_dir),
            "--output-dir",
            str(evidence),
        ],
        capsys,
    )
    assert "already exists" in error["error"]
