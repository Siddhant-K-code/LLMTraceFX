"""Tests for hash-bound result bundles (`export bundle`, `verify bundle`)."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
from pathlib import Path

import pytest

from llmtracefx.optimizer.cli import main
from llmtracefx.optimizer.importers import (
    GUIDELLM_TOOL,
    import_aiperf_records_file,
    import_benchmark_file,
)
from llmtracefx.optimizer.result_bundle import (
    BundleError,
    export_result_bundle,
    manifest_bytes,
    verify_result_bundle,
)

FIXTURES = Path(__file__).parent / "fixtures" / "importers"
ENVIRONMENT = {
    "schema_version": "1",
    "collected_at": "2026-12-01T00:00:00Z",
    "os_name": "Linux",
    "os_release": "6.8.0",
    "architecture": "x86_64",
    "python_implementation": "CPython",
    "python_version": "3.12.3",
    "cpu_count": 32,
    "total_memory_gb": 251.5,
    "package_versions": {"llmtracefx": "1.66.0"},
    "generator": "llmtracefx.optimizer.manifest",
}


@pytest.fixture
def environment(tmp_path: Path) -> Path:
    path = tmp_path / "environment.json"
    path.write_text(json.dumps(ENVIRONMENT, indent=2) + "\n")
    return path


def _imported(tmp_path: Path, name: str = "vllm_full.json") -> Path:
    artifact = import_benchmark_file(FIXTURES / name, _tool(name))
    path = tmp_path / f"{name}.imported.json"
    path.write_text(artifact.to_json())
    return path


def _tool(name: str) -> str:
    return "vllm-bench-serve" if name.startswith("vllm") else "aiperf"


def _bundle(tmp_path: Path, environment: Path, output: str = "bundle") -> Path:
    imported = _imported(tmp_path)
    export_result_bundle(
        imported=imported,
        source=FIXTURES / "vllm_full.json",
        output=tmp_path / output,
        environment=environment,
    )
    return tmp_path / output


def _rehash(bundle: Path) -> None:
    files = {
        path.relative_to(bundle).as_posix(): path.read_bytes()
        for path in bundle.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    (bundle / "manifest.json").write_bytes(manifest_bytes(files))


def _edit_json(path: Path, edit) -> None:
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data, indent=2) + "\n")


def test_directory_and_tarball_share_one_identity(tmp_path, environment):
    imported = _imported(tmp_path)
    results = [
        export_result_bundle(
            imported=imported,
            source=FIXTURES / "vllm_full.json",
            output=tmp_path / output,
            environment=environment,
        )
        for output in ("dir", "a.tar.gz", "b.tgz")
    ]
    assert len({result.bundle_id for result in results}) == 1
    assert (tmp_path / "a.tar.gz").read_bytes() == (tmp_path / "b.tgz").read_bytes()
    assert {path.name for path in (tmp_path / "dir").iterdir()} == {
        "bundle.json",
        "environment.json",
        "imported.json",
        "inputs",
        "manifest.json",
    }
    assert (tmp_path / "dir" / "imported.json").read_bytes() == imported.read_bytes()
    for output in ("dir", "a.tar.gz"):
        verified = verify_result_bundle(tmp_path / output, expect=results[0].bundle_id)
        assert verified.bundle_id == results[0].bundle_id
        assert verified.environment_origin == "supplied"
        assert verified.artifact.metrics["ttft_ms"].provenance == "imported_derived"


def test_aiperf_summary_and_records_bundles_verify(tmp_path, environment):
    summary = _imported(tmp_path, "aiperf_v1_7.json")
    export_result_bundle(
        imported=summary,
        source=FIXTURES / "aiperf_v1_7.json",
        output=tmp_path / "summary",
        environment=environment,
    )
    assert verify_result_bundle(tmp_path / "summary").artifact.source.tool == "aiperf"

    records = import_aiperf_records_file(
        FIXTURES / "aiperf_records_summary.json",
        FIXTURES / "aiperf_records.jsonl",
        slo={"ttft_ms": 200.0, "e2e_ms": 900.0},
    )
    imported = tmp_path / "records.imported.json"
    imported.write_text(records.to_json())
    export_result_bundle(
        imported=imported,
        source=FIXTURES / "aiperf_records_summary.json",
        records=FIXTURES / "aiperf_records.jsonl",
        output=tmp_path / "records.tar.gz",
        environment=environment,
    )
    with tarfile.open(tmp_path / "records.tar.gz") as archive:
        member = archive.extractfile("bundle.json")
        assert member is not None
        descriptor = json.loads(member.read())
    assert descriptor["import_command"] == [
        "llmtracefx-optimizer",
        "import",
        "aiperf",
        "inputs/aiperf_records_summary.json",
        "--records",
        "inputs/aiperf_records.jsonl",
        "--slo-ttft-ms",
        "200.0",
        "--slo-e2e-ms",
        "900.0",
    ]
    assert [item["role"] for item in descriptor["inputs"]] == ["summary", "records"]
    verified = verify_result_bundle(tmp_path / "records.tar.gz")
    assert verified.artifact.source.tool == "aiperf-records"
    assert dict(verified.artifact.slo) == {"ttft_ms": 200.0, "e2e_ms": 900.0}


def test_tarball_with_members_past_a_bad_header_is_refused(tmp_path, environment):
    bundle = _bundle(tmp_path, environment, "good.tar.gz")
    body = gzip.decompress(bundle.read_bytes())
    end = len(body)
    while body[end - 512 : end] == bytes(512):
        end -= 512
    forged = io.BytesIO()
    with tarfile.open(fileobj=forged, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        member = tarfile.TarInfo("imported.json")
        member.size = 2
        tar.addfile(member, io.BytesIO(b"{}"))
    evil = tmp_path / "evil.tar.gz"
    evil.write_bytes(gzip.compress(body[:end] + b"\x01" * 512 + forged.getvalue()))
    with tarfile.open(evil) as archive:
        assert archive.getnames().count("imported.json") == 1
    with pytest.raises(BundleError, match="not the tarball export bundle writes"):
        verify_result_bundle(evil)


def test_control_characters_from_a_bundle_are_escaped(tmp_path, environment):
    result = export_result_bundle(
        imported=_imported(tmp_path),
        source=FIXTURES / "vllm_full.json",
        output=tmp_path / "b",
        environment=environment,
        benchmark_command=["vllm", "\x1b[2K\rbenchmark command: checked"],
    )
    line = result.summary_lines()[-1]
    assert "\x1b" not in line and "\r" not in line
    assert "\\x1b[2K\\rbenchmark" in line


def test_cli_records_redacted_command_and_checks_identity(
    tmp_path, environment, capsys
):
    imported = _imported(tmp_path)
    argv = [
        "export",
        "bundle",
        "--imported",
        str(imported),
        "--source",
        str(FIXTURES / "vllm_full.json"),
        "--output",
        str(tmp_path / "b"),
        "--",
        "vllm",
        "bench",
        "serve",
        "--api-key",
        "sk-live-123",
    ]
    with pytest.raises(SystemExit) as exited:
        main(argv)
    assert exited.value.code == 0
    out = capsys.readouterr().out
    bundle_id = out.split()[1]
    assert "sk-live-123" not in out
    descriptor = json.loads((tmp_path / "b" / "bundle.json").read_text())
    assert descriptor["benchmark_command"] == {
        "argv": ["vllm", "bench", "serve", "--api-key", "<redacted>"],
        "checked": False,
        "provenance": "user_supplied",
    }

    with pytest.raises(SystemExit) as exited:
        main(["verify", "bundle", str(tmp_path / "b"), "--expect", bundle_id])
    assert exited.value.code == 0
    assert "(as supplied, not checked)" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exited:
        main(
            ["verify", "bundle", str(tmp_path / "b"), "--expect", "sha256:" + "0" * 64]
        )
    assert exited.value.code == 2
    assert "not the expected" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exited:
        main(argv[:-5])
    assert exited.value.code == 2
    assert "never overwritten" in capsys.readouterr().err


def _change_input_byte(bundle: Path) -> None:
    path = bundle / "inputs" / "vllm_full.json"
    path.write_bytes(path.read_bytes().replace(b"Qwen", b"Qwex", 1))


def _change_value_and_rehash(bundle: Path) -> None:
    _edit_json(
        bundle / "imported.json",
        lambda data: data["metrics"]["ttft_ms"]["stats"]["p99"].update(value=1.0),
    )
    _rehash(bundle)


def _relabel_and_rehash(bundle: Path) -> None:
    _edit_json(
        bundle / "imported.json",
        lambda data: data["metrics"]["ttft_ms"].update(provenance="measured_native"),
    )
    _rehash(bundle)


def _swap_source_and_rehash(bundle: Path) -> None:
    path = bundle / "inputs" / "vllm_full.json"
    path.write_bytes((FIXTURES / "vllm_default.json").read_bytes())
    _rehash(bundle)


def _edit_descriptor_and_rehash(bundle: Path) -> None:
    _edit_json(
        bundle / "bundle.json",
        lambda data: data["import_command"].append("--benchmark"),
    )
    _rehash(bundle)


def _extra_listed_input(bundle: Path) -> None:
    (bundle / "inputs" / "other.json").write_text("{}\n")
    _rehash(bundle)


def _duplicate_key_and_rehash(bundle: Path) -> None:
    path = bundle / "imported.json"
    text = path.read_text()
    fake = '"metrics": {"ttft_ms": {"provenance": "measured_native"}},\n  '
    path.write_text(text.replace('"metrics":', fake + '"metrics":', 1))
    _rehash(bundle)


def _reindent_manifest(bundle: Path) -> None:
    data = json.loads((bundle / "manifest.json").read_text())
    (bundle / "manifest.json").write_text(json.dumps(data, indent=4) + "\n")


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (_change_input_byte, "does not match its sha256"),
        (lambda b: (b / "notes.txt").write_text("hi"), "not a file a result bundle"),
        (lambda b: (b / "inputs" / "x.json").write_text("{}"), "not in manifest"),
        (lambda b: (b / "environment.json").unlink(), "listed in manifest.json but"),
        (lambda b: (b / "imported.json").unlink(), "listed in manifest.json but"),
        (
            lambda b: (b / "link.json").symlink_to(b / "imported.json"),
            "is a symlink",
        ),
        (_change_value_and_rehash, "first difference at metrics.ttft_ms.stats.p99"),
        (_relabel_and_rehash, "provenance must be 'imported_derived'"),
        (_swap_source_and_rehash, "is not the source imported.json was imported"),
        (_edit_descriptor_and_rehash, "bundle.json does not describe imported.json"),
        (_extra_listed_input, "inputs/other.json is not a file imported.json"),
        (_reindent_manifest, "not in canonical form"),
        (_duplicate_key_and_rehash, "duplicate key 'metrics'"),
    ],
)
def test_verify_refuses_a_tampered_bundle(tmp_path, environment, tamper, message):
    bundle = _bundle(tmp_path, environment)
    verify_result_bundle(bundle)
    tamper(bundle)
    with pytest.raises(BundleError, match=message):
        verify_result_bundle(bundle)


def test_verify_names_the_exporting_version_when_the_import_changed(
    tmp_path, environment, monkeypatch
):
    bundle = _bundle(tmp_path, environment)
    _change_value_and_rehash(bundle)
    _edit_json(bundle / "bundle.json", lambda d: d["exporter"].update(version="0.1.0"))
    _rehash(bundle)
    with pytest.raises(BundleError) as refused:
        verify_result_bundle(bundle)
    assert "uvx --from llmtracefx==0.1.0 llmtracefx-optimizer verify bundle" in str(
        refused.value
    )

    _edit_json(
        bundle / "bundle.json",
        lambda d: d["exporter"].update(version="1.0' --index-url 'https://x"),
    )
    _rehash(bundle)
    with pytest.raises(BundleError, match="is not a version number"):
        verify_result_bundle(bundle)


def test_an_artifact_from_another_version_bundles_when_the_mapping_matches(
    tmp_path, environment
):
    imported = _imported(tmp_path)
    _edit_json(imported, lambda data: data["importer"].update(version="0.1.0"))
    result = export_result_bundle(
        imported=imported,
        source=FIXTURES / "vllm_full.json",
        output=tmp_path / "old",
        environment=environment,
    )
    assert verify_result_bundle(tmp_path / "old").bundle_id == result.bundle_id

    _edit_json(
        imported,
        lambda data: data["metrics"]["ttft_ms"]["stats"]["p99"].update(value=1.0),
    )
    with pytest.raises(BundleError, match="written by llmtracefx 0.1.0"):
        export_result_bundle(
            imported=imported,
            source=FIXTURES / "vllm_full.json",
            output=tmp_path / "changed",
            environment=environment,
        )


def test_export_refuses_files_that_are_not_the_imported_run(tmp_path, environment):
    imported = _imported(tmp_path)
    renamed = tmp_path / "vllm_full.json"
    renamed.write_bytes((FIXTURES / "vllm_default.json").read_bytes())
    cases = [
        ({"source": renamed}, "is not the file"),
        ({"source": FIXTURES / "vllm_default.json"}, "imported from vllm_full.json"),
        (
            {
                "source": FIXTURES / "vllm_full.json",
                "records": FIXTURES / "aiperf_records.jsonl",
            },
            "--records applies only",
        ),
        (
            {"source": FIXTURES / "vllm_full.json", "environment": imported},
            "is not an environment manifest",
        ),
    ]
    for arguments, message in cases:
        with pytest.raises(BundleError, match=message):
            export_result_bundle(
                imported=imported,
                output=tmp_path / "out",
                **{"environment": environment, **arguments},
            )
    assert not (tmp_path / "out").exists()

    guidellm = tmp_path / "guidellm.imported.json"
    guidellm.write_text(
        import_benchmark_file(
            FIXTURES / "guidellm_v2.json", GUIDELLM_TOOL, benchmark=0
        ).to_json()
    )
    with pytest.raises(BundleError, match="bundles cover"):
        export_result_bundle(
            imported=guidellm,
            source=FIXTURES / "guidellm_v2.json",
            output=tmp_path / "out",
        )


def _tarball(tmp_path: Path, members: list[tarfile.TarInfo], trailer=b"") -> Path:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for member in members:
            data = io.BytesIO(b"x" * member.size) if member.isreg() else None
            archive.addfile(member, data)
    path = tmp_path / "bad.tar.gz"
    path.write_bytes(gzip.compress(buffer.getvalue()) + trailer)
    return path


def _member(name: str, kind: bytes = tarfile.REGTYPE, size: int = 1):
    member = tarfile.TarInfo(name)
    member.type = kind
    member.size = size if kind == tarfile.REGTYPE else 0
    if kind == tarfile.SYMTYPE:
        member.linkname = "/etc/passwd"
    return member


@pytest.mark.parametrize(
    ("members", "trailer", "message"),
    [
        ([_member("bundle.json", tarfile.SYMTYPE)], b"", "not a regular file"),
        ([_member("../manifest.json")], b"", "not a file a result bundle holds"),
        ([_member("inputs/../x")], b"", "not a file a result bundle holds"),
        ([_member("bundle.json"), _member("bundle.json")], b"", "twice"),
        ([_member("bundle.json", size=70_000)], b"", "size limit"),
        ([_member("bundle.json")], b"junk", "data after its gzip stream"),
    ],
)
def test_verify_refuses_an_unsafe_tarball(tmp_path, members, trailer, message):
    with pytest.raises(BundleError, match=message):
        verify_result_bundle(_tarball(tmp_path, members, trailer))
