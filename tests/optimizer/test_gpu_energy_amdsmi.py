"""Tests for ``gpu-energy --source amdsmi``: the amdsmi binding layer, the
energy accumulator window, wrap handling, attribution and the CLI. amdsmi is
always a fake here."""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from _fake_amdsmi import (
    RESOLUTION_UJ,
    AmdSmiStatus,
    FakeAmdDevice,
    FakeAmdsmi,
    fake_amdsmi_module,
)
from _fake_nvml import FakeClock, FakeLauncher, FakeProcessTable
from test_schema import make_record

from llmtracefx.optimizer import cli as optimizer_cli
from llmtracefx.optimizer.gpu_energy import amd_smi
from llmtracefx.optimizer.gpu_energy import cli as gpu_cli
from llmtracefx.optimizer.gpu_energy.amd_capability import probe_amdsmi_capability
from llmtracefx.optimizer.gpu_energy.amd_evidence import build_amdsmi_evidence
from llmtracefx.optimizer.gpu_energy.amd_smi import (
    AmdsmiModuleBackend,
    load_amdsmi_backend,
)
from llmtracefx.optimizer.gpu_energy.amd_window import record_amdsmi_window
from llmtracefx.optimizer.gpu_energy.nvml import NvmlCallError, NvmlUnavailable
from llmtracefx.optimizer.gpu_energy.record_power import (
    GPU_ENERGY_EVIDENCE_FILE,
    apply_gpu_energy,
)
from llmtracefx.optimizer.gpu_energy.window import FOREIGN

CHILD_PID = 4242
WRAP = 1 << 32


def _child_listed(_t: float) -> tuple[int, ...]:
    return (CHILD_PID,)


def _measure(
    devices: list[FakeAmdDevice],
    *,
    runtime_s: float = 1.0,
    exit_code: int = 0,
    interval_ms: float = 100,
    max_samples: int = 100_000,
    classes: dict[int, str] | None = None,
    assume_isolated: bool = False,
    started_at: str = "2026-01-01T00:00:00.000000Z",
    ended_at: str = "2026-01-01T00:00:01.000000Z",
) -> dict[str, Any]:
    clock = FakeClock()
    backend = FakeAmdsmi(devices, clock)
    capability = probe_amdsmi_capability(backend)
    record = record_amdsmi_window(
        backend,
        [device.index for device in capability.devices],
        ["python", "infer.py"],
        interval_ms=interval_ms,
        max_samples=max_samples,
        clock=clock,
        sleep=clock.sleep,
        launcher=FakeLauncher(clock, runtime_s=runtime_s, exit_code=exit_code),
        process_table=FakeProcessTable(classes),
    )
    return build_amdsmi_evidence(
        record,
        list(capability.devices),
        versions=capability.versions,
        argv=["python", "infer.py"],
        started_at=started_at,
        ended_at=ended_at,
        assume_isolated=assume_isolated,
    )


def test_energy_is_accumulator_delta_times_resolution() -> None:
    evidence = _measure([FakeAmdDevice(power_w=300.0, pids=_child_listed)])

    device = evidence["devices"][0]
    assert evidence["source"] == evidence["collector"]["name"] == "amdsmi"
    assert device["energy_refused_reason"] is None
    assert device["energy"]["provenance"] == "measured_native"
    assert device["energy"]["method"] == "energy_accumulator_delta_times_resolution"
    assert device["energy"]["value"] == pytest.approx(300.0, abs=1e-3)
    assert device["average_power"]["method"] == "energy_over_driver_timestamp_span"
    assert device["average_power"]["value"] == pytest.approx(300.0, rel=1e-4)
    counter = device["energy_counter"]
    assert counter["resolution_uj"] == RESOLUTION_UJ
    assert counter["wraps"] == 0
    assert counter["columns"] == ["offset_ms", "accumulator", "driver_timestamp_ns"]
    assert device["sampled_power_integral"] is None
    assert device["sampled_power_refused_reason"] == "not_sampled_by_source"
    assert evidence["attribution"]["status"] == "no_foreign_process_observed"
    assert evidence["highlights"]["gpu_energy"]["value"] == pytest.approx(
        300.0, abs=1e-3
    )


def test_a_32_bit_wrap_within_the_power_bound_is_counted() -> None:
    # Probe, start, three ticks and the end read.
    script = [0, WRAP - 3000, WRAP - 1000, 1000, 3000, 3000]
    evidence = _measure(
        [FakeAmdDevice(energy_script=script, pids=_child_listed)], runtime_s=0.25
    )

    device = evidence["devices"][0]
    assert device["energy_counter"]["wraps"] == 1
    assert device["energy"]["value"] == pytest.approx(6000 * RESOLUTION_UJ / 1e6)
    assert device["energy_counter"]["wrap_check"] == {
        "assumed_counter_bits": 32,
        "power_bound_w": 1500.0,
        "basis": "twice_power_cap",
    }


@pytest.mark.parametrize(
    ("script", "power_cap_w", "reason"),
    [
        # A 32 bit wrap would mean about 45 kW over one 100 ms step.
        ([0, 4_000_000_000, 100, 100], 750.0, "counter_reset"),
        ([0, 4_000_000_000, 100, 100], None, "counter_reset"),
        # A 64 bit counter going backwards cannot be a wrap.
        ([0, 2**40, 2**40 - 5, 2**40 - 5], 750.0, "counter_reset"),
        ([0, 500, 500, 500], 750.0, "stale_counter"),
    ],
)
def test_backward_or_stale_counters_are_refused(
    script: list[int], power_cap_w: float | None, reason: str
) -> None:
    evidence = _measure(
        [FakeAmdDevice(energy_script=script, power_cap_w=power_cap_w)],
        runtime_s=0.05,
    )

    device = evidence["devices"][0]
    assert device["energy"] is None
    assert device["average_power"] is None
    assert device["energy_refused_reason"] == reason
    if power_cap_w is None:
        assert device["energy_counter"]["wrap_check"]["basis"] == (
            "default_without_power_cap"
        )


def test_a_step_long_enough_to_hide_a_whole_wrap_is_refused() -> None:
    # 2^32 counts are about 65.7 kJ. At twice a 750 W cap that is 43.8 s.
    evidence = _measure([FakeAmdDevice(power_w=10.0)], runtime_s=30, interval_ms=60_000)

    assert evidence["devices"][0]["energy_refused_reason"] == "step_could_hide_wrap"


@pytest.mark.parametrize(
    ("device", "max_samples", "reason"),
    [
        (
            FakeAmdDevice(energy_error_calls=frozenset({1})),
            100_000,
            "counter_call_failed",
        ),
        (
            FakeAmdDevice(
                energy_error_calls=frozenset({12}), energy_error="no_permission"
            ),
            100_000,
            "counter_no_permission",
        ),
        (FakeAmdDevice(), 2, "sample_cap_reached"),
    ],
)
def test_failed_edge_reads_and_a_capped_series_refuse_the_energy(
    device: FakeAmdDevice, max_samples: int, reason: str
) -> None:
    # Probe, start, ten ticks, end: call 12 is the end read.
    evidence = _measure([device], max_samples=max_samples)

    assert evidence["devices"][0]["energy_refused_reason"] == reason
    assert evidence["totals"]["energy"] is None


def test_a_failed_mid_window_poll_is_counted_and_skipped() -> None:
    evidence = _measure(
        [FakeAmdDevice(energy_error_calls=frozenset({5}), pids=_child_listed)]
    )

    device = evidence["devices"][0]
    assert device["energy_counter"]["poll_errors"] == {"call_failed": 1}
    assert device["energy"]["value"] == pytest.approx(300.0, abs=1e-3)


def test_a_foreign_process_contaminates_the_window() -> None:
    evidence = _measure(
        [FakeAmdDevice(pids=lambda _t: (CHILD_PID, 777))], classes={777: FOREIGN}
    )

    attribution = evidence["attribution"]
    assert attribution["status"] == "contaminated"
    assert attribution["processes"][0]["seen_by"] == ["process_list"]
    assert evidence["highlights"] == {}


def test_attribution_names_amdsmi_and_the_missing_utilization_source() -> None:
    evidence = _measure([FakeAmdDevice(pids=_child_listed)])

    attribution = evidence["attribution"]
    assert attribution["utilization"]["source"] is None
    assert attribution["utilization"]["complete"] is False
    assert "no per process samples" in attribution["reason"]


@pytest.mark.parametrize(
    ("device", "fragment"),
    [
        (
            FakeAmdDevice(pids_error="list_truncated"),
            "amdsmi process listing failed (list_truncated)",
        ),
        (
            FakeAmdDevice(partition="CPX", pids=_child_listed),
            "compute partitioning is enabled (GPU 0 is CPX)",
        ),
        (FakeAmdDevice(), "amdsmi never listed the command"),
    ],
)
def test_unverifiable_windows_say_why(device: FakeAmdDevice, fragment: str) -> None:
    evidence = _measure([device])

    attribution = evidence["attribution"]
    assert attribution["status"] == "unverifiable"
    assert fragment in attribution["reason"]
    assert evidence["highlights_withheld_reason"] == attribution["reason"]


def test_amd_evidence_fills_record_power(tmp_path: Path) -> None:
    evidence = _measure([FakeAmdDevice(pids=_child_listed)])
    sidecar = tmp_path / GPU_ENERGY_EVIDENCE_FILE
    sidecar.write_text(json.dumps(evidence), encoding="utf-8")

    record = apply_gpu_energy(
        make_record(
            started_at="2026-01-01T00:00:00.100000Z",
            ended_at="2026-01-01T00:00:00.900000Z",
        ),
        sidecar,
    )

    assert record.power.energy.value == evidence["devices"][0]["energy"]["value"]
    source = record.power.source
    assert source.collector == "amdsmi"
    assert source.device_names == ("AMD Instinct MI300X",)
    assert source.energy_method == "energy_accumulator_delta_times_resolution"


# The binding layer, against a fake ``amdsmi`` module.


def test_module_backend_reads_units_as_documented() -> None:
    backend = AmdsmiModuleBackend(fake_amdsmi_module())
    backend.init()

    count = backend.energy_count(0)
    assert (count.accumulator, count.resolution_uj, count.timestamp_ns) == (
        123_456,
        RESOLUTION_UJ,
        9_000_000_000,
    )
    assert backend.power_cap_w(0) == 750.0
    assert backend.compute_partition(0) == "CPX"
    assert backend.running_pids(1) == (3, 7)
    assert backend.device_count() == 2
    assert backend.device_name(0) == "AMD Instinct MI300X"
    assert backend.versions() == {
        "amdsmi_lib_version": "26.2.0",
        "rocm_version": "7.2.4",
        "driver_version": "6.16.6",
        "amdsmi_package_version": "27.2.0",
    }
    with pytest.raises(NvmlCallError) as excinfo:
        backend.energy_count(2)
    assert excinfo.value.reason == "call_failed"


@pytest.mark.parametrize(
    ("function", "status", "reason"),
    [
        ("amdsmi_get_energy_count", AmdSmiStatus.NOT_SUPPORTED, "not_supported"),
        ("amdsmi_get_energy_count", AmdSmiStatus.NO_PERM, "no_permission"),
        ("amdsmi_get_energy_count", AmdSmiStatus.OUT_OF_RESOURCES, "call_failed"),
        (
            "amdsmi_get_gpu_process_list",
            AmdSmiStatus.OUT_OF_RESOURCES,
            "list_truncated",
        ),
        ("amdsmi_get_gpu_process_list", 999, "call_failed"),
    ],
)
def test_module_backend_maps_status_codes(
    function: str, status: int, reason: str
) -> None:
    backend = AmdsmiModuleBackend(fake_amdsmi_module(errors={function: int(status)}))

    call = (
        backend.energy_count
        if function == "amdsmi_get_energy_count"
        else backend.running_pids
    )
    with pytest.raises(NvmlCallError) as excinfo:
        call(0)
    assert excinfo.value.reason == reason


@pytest.mark.parametrize(
    ("status", "state"),
    [
        (AmdSmiStatus.DRIVER_NOT_LOADED, "driver_unavailable"),
        (AmdSmiStatus.FAIL_LOAD_MODULE, "library_unavailable"),
        (AmdSmiStatus.INIT_ERROR, "amdsmi_error"),
    ],
)
def test_module_backend_init_failures_are_typed(status: int, state: str) -> None:
    backend = AmdsmiModuleBackend(fake_amdsmi_module(init_error=int(status)))

    with pytest.raises(NvmlUnavailable) as excinfo:
        backend.init()
    assert excinfo.value.state == state


def test_missing_amdsmi_package_is_extra_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "amdsmi", None)

    with pytest.raises(NvmlUnavailable) as excinfo:
        load_amdsmi_backend()
    assert excinfo.value.state == "extra_missing"


def test_missing_rocm_library_is_typed_and_keeps_stdout_clean(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The real binding prints the loader error and raises KeyError.
    (tmp_path / "amdsmi.py").write_text(
        "print('libamd_smi.so: cannot open shared object file')\n"
        "raise KeyError('ROCM_PATH')\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "amdsmi", raising=False)

    with pytest.raises(NvmlUnavailable) as excinfo:
        load_amdsmi_backend()

    assert excinfo.value.state == "library_unavailable"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "libamd_smi.so" in captured.err


def test_a_rocm_library_older_than_the_package_is_library_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def import_module(_name: str) -> Any:
        raise AttributeError("libamd_smi.so: undefined symbol: amdsmi_init")

    monkeypatch.setattr(amd_smi.importlib, "import_module", import_module)

    with pytest.raises(NvmlUnavailable) as excinfo:
        load_amdsmi_backend()
    assert excinfo.value.state == "library_unavailable"


# The CLI.


@pytest.fixture
def amd_cli(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    clock = FakeClock()
    state: dict[str, Any] = {
        "devices": [FakeAmdDevice(pids=_child_listed)],
        "init_error": None,
    }

    def factory() -> FakeAmdsmi:
        state["backend"] = FakeAmdsmi(
            state["devices"], clock, init_error=state["init_error"]
        )
        return state["backend"]

    def run_window(*args: Any, **kwargs: Any) -> Any:
        return functools.partial(
            record_amdsmi_window,
            clock=clock,
            sleep=clock.sleep,
            launcher=FakeLauncher(clock),
            process_table=FakeProcessTable(),
        )(*args, **kwargs)

    monkeypatch.setattr(gpu_cli, "amdsmi_backend_factory", factory)
    monkeypatch.setattr(gpu_cli, "run_amdsmi_window", run_window)
    return state


def _run_cli(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as excinfo:
        optimizer_cli.main(argv)
    return int(excinfo.value.code or 0)


def test_cli_capability_reports_amdsmi(
    amd_cli: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_cli(["gpu-energy", "capability", "--source", "amdsmi"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "amdsmi"
    assert report["devices"][0]["compute_partition"] == "SPX"
    assert amd_cli["backend"].shutdowns == 1


def test_cli_capability_exits_3_without_amdsmi(amd_cli: dict[str, Any]) -> None:
    amd_cli["init_error"] = NvmlUnavailable("extra_missing", "no amdsmi")
    assert _run_cli(["gpu-energy", "capability", "--source", "amdsmi"]) == 3


def test_cli_capability_exits_3_when_no_gpu_has_the_counter(
    amd_cli: dict[str, Any],
) -> None:
    amd_cli["devices"] = [FakeAmdDevice(energy_unsupported="not_supported")]
    assert _run_cli(["gpu-energy", "capability", "--source", "amdsmi"]) == 3


def test_cli_record_writes_amd_evidence(
    amd_cli: dict[str, Any], tmp_path: Path
) -> None:
    output = tmp_path / "gpu.json"
    code = _run_cli(
        [
            "gpu-energy",
            "record",
            "--source",
            "amdsmi",
            "--output",
            str(output),
            "--",
            "python",
            "infer.py",
        ]
    )

    assert code == 0
    evidence = json.loads(output.read_text())
    assert evidence["source"] == "amdsmi"
    assert evidence["devices"][0]["energy"]["value"] == pytest.approx(300.0, abs=1e-3)
    assert amd_cli["backend"].shutdowns == 1


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--scrape-interval-ms", "50"], "applies only to --source dcgm-exporter"),
        (["--device", "3"], "amdsmi lists 1 GPU(s)"),
    ],
)
def test_cli_record_rejects_bad_amdsmi_arguments(
    amd_cli: dict[str, Any],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    message: str,
) -> None:
    output = tmp_path / "gpu.json"
    argv = ["gpu-energy", "record", "--source", "amdsmi", "--output", str(output)]
    assert _run_cli([*argv, *extra, "--", "python", "infer.py"]) == 1
    assert message in capsys.readouterr().err
    assert not output.exists()
