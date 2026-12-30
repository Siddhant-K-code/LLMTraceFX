"""Tests for the ``workloads run-api`` CLI surface.

No test here performs a network request. The dry-run tests install a
transport that fails if it is ever opened, and the execution tests inject
one that replays recorded byte chunks. No real API key is used and neither
OpenRouter nor Z.ai is ever contacted; both appear only as configuration.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shlex
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from llmtracefx.optimizer import cli
from llmtracefx.optimizer.collectors.openai_api import HTTPRequest
from llmtracefx.optimizer.workloads import api_budget
from llmtracefx.optimizer.workloads.api_budget import BudgetGate
from llmtracefx.optimizer.workloads.catalog import (
    STRUCTURED_JSON_PROFILE_EXTRACTION,
)
from llmtracefx.optimizer.workloads.matrix import (
    DECODE_MODE_AUTOREGRESSIVE,
    DECODE_MODE_NATIVE_MTP,
    MatrixManifest,
    generate_matrix,
    write_matrix,
)
from llmtracefx.optimizer.workloads.schema import ContextTier

API_KEY = "run-api-cli-test-key-not-a-real-credential"
ENV_VAR = "LLMTRACEFX_TEST_API_KEY"
GOOD_JSON_ANSWER = '{"name": "Priya", "age": 34, "is_active": true}'


class ExplodingTransport:
    def open_stream(self, request: HTTPRequest) -> Any:
        raise AssertionError("no network request should have been attempted")


class FakeResponse:
    def __init__(self, chunks: list[bytes], status_code: int = 200) -> None:
        self._chunks = chunks
        self._status_code = status_code

    @property
    def status_code(self) -> int:
        return self._status_code

    @property
    def headers(self) -> Mapping[str, str]:
        return {}

    def iter_bytes(self) -> Iterator[bytes]:
        yield from self._chunks

    def close(self) -> None:
        return None


class FakeTransport:
    """Class-level request log, so the CLI can construct it itself."""

    requests: list[HTTPRequest] = []
    chunks: list[bytes] = []
    status_code: int = 200

    def open_stream(self, request: HTTPRequest) -> FakeResponse:
        FakeTransport.requests.append(request)
        return FakeResponse(FakeTransport.chunks, FakeTransport.status_code)


def sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def answer_stream(answer: str) -> list[bytes]:
    return [
        sse(
            {
                "id": "chatcmpl-1",
                "model": "glm-5.3",
                "choices": [{"index": 0, "delta": {"content": answer}}],
            }
        ),
        sse(
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
            }
        ),
        b"data: [DONE]\n\n",
    ]


@pytest.fixture(autouse=True)
def _reset_fake_transport() -> Iterator[None]:
    FakeTransport.requests = []
    FakeTransport.chunks = answer_stream(GOOD_JSON_ANSWER)
    FakeTransport.status_code = 200
    yield
    FakeTransport.requests = []


@pytest.fixture(autouse=True)
def _no_real_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts unable to reach the network.

    Tests that need a response opt in by swapping in ``FakeTransport``.
    """
    monkeypatch.setattr(cli, "UrllibStreamingTransport", ExplodingTransport)


def build_matrix(tmp_path: Path) -> Path:
    output_dir = tmp_path / "matrix"
    manifest = generate_matrix(
        model_id="local/test-model",
        model_family="qwen3_next",
        output_dir=str(output_dir),
        workloads=(STRUCTURED_JSON_PROFILE_EXTRACTION,),
        context_tiers=(ContextTier.TIER_2K,),
        mtp_depths=(2,),
    )
    write_matrix(manifest)
    return output_dir / "manifest.json"


def base_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "workloads",
        "run-api",
        "--matrix",
        str(build_matrix(tmp_path)),
        "--output-dir",
        str(tmp_path / "results"),
        "--model-id",
        "z-ai/glm-5.3",
        *extra,
    ]


def invoke(argv: list[str]) -> int:
    parser = cli.build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def run_main(argv: list[str]) -> tuple[int, str, str]:
    """Drive ``cli.main`` the way a shell does, capturing both streams.

    ``invoke`` reaches past ``main`` straight to the handler, which skips
    the credential-flag refusal and the argv scrub that only ``main``
    installs. Anything asserting that a value never surfaces has to go
    through here, or it is testing a path no user takes.
    """
    stdout, stderr = io.StringIO(), io.StringIO()
    code = 0
    try:
        with (
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            cli.main(argv)
    except SystemExit as exit_error:
        code = int(exit_error.code or 0)
    return code, stdout.getvalue(), stderr.getvalue()


# --- Profiles ----------------------------------------------------------------


def test_list_api_profiles_prints_both_documented_profiles(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert invoke(["workloads", "list-api-profiles"]) == 0
    payload = json.loads(capsys.readouterr().out)
    by_name = {profile["name"]: profile for profile in payload["profiles"]}
    assert by_name["openrouter"]["endpoint"] == (
        "https://openrouter.ai/api/v1/chat/completions"
    )
    assert by_name["openrouter"]["credential_env_var"] == "OPENROUTER_API_KEY"
    assert "z-ai/glm-5.3" in by_name["openrouter"]["documented_model_ids"]
    assert by_name["z.ai"]["endpoint"] == (
        "https://api.z.ai/api/paas/v4/chat/completions"
    )


@pytest.mark.parametrize(
    ("profile", "endpoint", "env_var"),
    [
        ("openrouter", "https://openrouter.ai", "OPENROUTER_API_KEY"),
        ("z.ai", "https://api.z.ai", "ZAI_API_KEY"),
    ],
)
def test_profile_supplies_endpoint_and_credential_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profile: str,
    endpoint: str,
    env_var: str,
) -> None:
    monkeypatch.setenv(env_var, API_KEY)
    code = invoke(
        base_argv(
            tmp_path,
            "--profile",
            profile,
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        )
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    plan = payload["rows"][0]["request_plan"]
    assert plan["endpoint_origin"] == endpoint
    assert plan["credential_env_var"] == env_var


def test_explicit_flags_override_the_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    code = invoke(
        base_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--provider",
            "self-hosted",
            "--endpoint",
            "https://vllm.internal.example/v1/chat/completions",
            "--api-key-env",
            ENV_VAR,
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        )
    )
    assert code == 0
    plan = json.loads(capsys.readouterr().out)["rows"][0]["request_plan"]
    assert plan["provider"] == "self-hosted"
    assert plan["endpoint_origin"] == "https://vllm.internal.example"


def test_unlisted_provider_works_without_a_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    code = invoke(
        base_argv(
            tmp_path,
            "--provider",
            "self-hosted",
            "--endpoint",
            "https://vllm.internal.example/v1/chat/completions",
            "--api-key-env",
            ENV_VAR,
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        )
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["rows"][0]["status"] == "ready"


def test_missing_binding_fields_without_a_profile_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert invoke(base_argv(tmp_path, "--dry-run")) == 1
    error = capsys.readouterr().err
    assert "--provider" in error
    assert "--endpoint" in error
    assert "--api-key-env" in error


# --- Dry run -----------------------------------------------------------------


def test_dry_run_writes_a_plan_and_performs_no_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    code = invoke(
        base_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        )
    )
    assert code == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["dry_run"] is True
    assert payload["network_request_performed"] is False
    assert payload["credential_env_var_present"] is True
    assert FakeTransport.requests == []

    written = (tmp_path / "results" / "api_request_plan.json").read_text(
        encoding="utf-8"
    )
    assert json.loads(written) == payload


def test_dry_run_reports_unsupported_and_ready_rows_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    assert invoke(base_argv(tmp_path, "--profile", "openrouter", "--dry-run")) == 0
    rows = json.loads(capsys.readouterr().out)["rows"]
    statuses = {row["decode_mode"]: row["status"] for row in rows}
    assert statuses[DECODE_MODE_AUTOREGRESSIVE] == "ready"
    assert statuses[DECODE_MODE_NATIVE_MTP] == "unsupported"


def test_dry_run_returns_two_when_a_row_is_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    code = invoke(
        base_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        )
    )
    assert code == 2
    assert json.loads(capsys.readouterr().out)["rows"][0]["status"] == "blocked"


def test_dry_run_with_no_matching_rows_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    code = invoke(
        base_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--run-id",
            "no-such-row",
            "--dry-run",
        )
    )
    assert code == 1
    assert "No matrix rows matched" in capsys.readouterr().err


def test_dry_run_rejects_a_plain_http_remote_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    code = invoke(
        base_argv(
            tmp_path,
            "--provider",
            "insecure",
            "--endpoint",
            "http://openrouter.ai/api/v1/chat/completions",
            "--api-key-env",
            ENV_VAR,
            "--dry-run",
        )
    )
    assert code == 1
    assert "must use https" in capsys.readouterr().err


# --- Execution ---------------------------------------------------------------


def test_successful_run_writes_artifacts_and_returns_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)

    code = invoke(
        base_argv(
            tmp_path, "--profile", "openrouter", "--mode", DECODE_MODE_AUTOREGRESSIVE
        )
    )
    assert code == 0
    assert len(FakeTransport.requests) == 1
    out = capsys.readouterr().out
    assert "[COMPLETED]" in out

    verification = json.loads(
        next((tmp_path / "results" / "runs").glob("*/verification.json")).read_text(
            encoding="utf-8"
        )
    )
    assert verification["backend"] == "openai-api"
    assert verification["provider"] == "openrouter"
    assert verification["api_model_id"] == "z-ai/glm-5.3"
    assert verification["artifacts_verified"] is True


def test_provider_failure_returns_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    FakeTransport.status_code = 503
    FakeTransport.chunks = [b'{"error": {"message": "upstream is down"}}']

    code = invoke(
        base_argv(
            tmp_path, "--profile", "openrouter", "--mode", DECODE_MODE_AUTOREGRESSIVE
        )
    )
    assert code == 1
    assert "[FAILED]" in capsys.readouterr().out


def test_native_mtp_only_selection_never_opens_a_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    # The transport stays ExplodingTransport from the autouse fixture, so
    # this asserts by construction that nothing was sent.
    code = invoke(
        base_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--mode",
            DECODE_MODE_NATIVE_MTP,
            "--reasoning-effort",
            "max",
        )
    )
    assert code == 0
    assert "[UNSUPPORTED]" in capsys.readouterr().out


def test_rerun_resumes_without_a_second_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    matrix = str(build_matrix(tmp_path))
    argv = [
        "workloads",
        "run-api",
        "--matrix",
        matrix,
        "--output-dir",
        str(tmp_path / "results"),
        "--model-id",
        "z-ai/glm-5.3",
        "--profile",
        "openrouter",
        "--mode",
        DECODE_MODE_AUTOREGRESSIVE,
    ]
    assert invoke(argv) == 0
    assert len(FakeTransport.requests) == 1

    capsys.readouterr()
    assert invoke(argv) == 0
    assert len(FakeTransport.requests) == 1, "resume must not re-issue a request"
    assert "[SKIPPED]" in capsys.readouterr().out


def test_no_resume_forces_a_second_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    matrix = str(build_matrix(tmp_path))
    argv = [
        "workloads",
        "run-api",
        "--matrix",
        matrix,
        "--output-dir",
        str(tmp_path / "results"),
        "--model-id",
        "z-ai/glm-5.3",
        "--profile",
        "openrouter",
        "--mode",
        DECODE_MODE_AUTOREGRESSIVE,
    ]
    assert invoke(argv) == 0
    assert invoke([*argv, "--no-resume"]) == 0
    assert len(FakeTransport.requests) == 2


def test_budget_gate_prevents_a_second_attempt_for_the_same_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    matrix = build_matrix(tmp_path)
    manifest = json.loads(matrix.read_text(encoding="utf-8"))
    entry = next(
        item
        for item in manifest["entries"]
        if item["decode_mode"] == DECODE_MODE_AUTOREGRESSIVE
    )
    routing_args = [
        "--temperature",
        "0",
        "--top-p",
        "1",
        "--reasoning-effort",
        "low",
        "--route-provider",
        "z-ai/fp8",
        "--disable-provider-fallbacks",
        "--require-provider-parameters",
        "--max-provider-prompt-price",
        "1.4",
        "--max-provider-completion-price",
        "4.4",
    ]
    assert (
        invoke(
            [
                "workloads",
                "run-api",
                "--matrix",
                str(matrix),
                "--output-dir",
                str(tmp_path / "preflight"),
                "--model-id",
                "z-ai/glm-5.3",
                "--profile",
                "openrouter",
                "--mode",
                DECODE_MODE_AUTOREGRESSIVE,
                *routing_args,
                "--dry-run",
            ]
        )
        == 0
    )
    request_plan = json.loads(capsys.readouterr().out)["rows"][0]["request_plan"]
    plan = tmp_path / "budget-plan.json"
    ledger = tmp_path / "budget-ledger.json"
    monkeypatch.setattr(
        api_budget,
        "_default_authorization_state_dir",
        lambda: tmp_path / "authorization-state",
    )
    plan_payload = {
        "schema_version": "3",
        "experiment_id": "cli-budget-test",
        "ledger_identity": "cli-budget-test-ledger",
        "ledger_file_name": ledger.name,
        "ledger_path_sha256": (
            "sha256:" + hashlib.sha256(str(ledger.resolve()).encode()).hexdigest()
        ),
        "authorized_total_usd": "5.00",
        "requests": [
            {
                "request_id": "only-attempt",
                "model_id": "z-ai/glm-5.3",
                "workload_id": entry["workload_id"],
                "workload_version": entry["workload_version"],
                "prompt_sha256": entry["prompt"]["prompt_hash"],
                "request_config_sha256": request_plan["config_hash"],
                "endpoint_origin": request_plan["endpoint_origin"],
                "endpoint_path": request_plan["endpoint_path"],
                "route_providers": ["z-ai/fp8"],
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_provider_prompt_price_per_million": "1.4",
                "max_provider_completion_price_per_million": "4.4",
                "reasoning_effort": "low",
                "input_token_ceiling": 20_000,
                "max_output_tokens": entry["max_tokens"],
                "prompt_usd_per_token": "0.0000014",
                "completion_usd_per_token": "0.0000044",
                "cached_prompt_usd_per_token": "0.00000026",
                "cache_write_billing": "included_in_uncached_prompt_rate",
                "reasoning_billing": "included_in_completion_tokens",
            }
        ],
    }
    plan_payload["plan_sha256"] = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                plan_payload,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
    )
    plan.write_text(
        json.dumps(plan_payload),
        encoding="utf-8",
    )
    BudgetGate.initialize(plan, ledger)
    argv = [
        "workloads",
        "run-api",
        "--matrix",
        str(matrix),
        "--output-dir",
        str(tmp_path / "results"),
        "--model-id",
        "z-ai/glm-5.3",
        "--profile",
        "openrouter",
        "--mode",
        DECODE_MODE_AUTOREGRESSIVE,
        *routing_args,
        "--budget-plan",
        str(plan),
        "--budget-ledger",
        str(ledger),
        "--budget-request-id",
        "only-attempt",
    ]

    assert invoke(argv) == 0
    assert len(FakeTransport.requests) == 1
    capsys.readouterr()
    assert invoke([*argv, "--no-resume"]) == 1
    assert len(FakeTransport.requests) == 1
    assert "automatic retries are forbidden" in capsys.readouterr().out


def test_reasoning_settings_reach_the_request_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)

    assert (
        invoke(
            base_argv(
                tmp_path,
                "--profile",
                "openrouter",
                "--mode",
                DECODE_MODE_AUTOREGRESSIVE,
                "--reasoning-effort",
                "high",
                "--thinking",
                "enabled",
                "--clear-thinking",
                "false",
            )
        )
        == 0
    )
    body = json.loads(FakeTransport.requests[0].body.decode("utf-8"))
    assert body["reasoning_effort"] == "high"
    assert body["thinking"] == {"type": "enabled", "clear_thinking": False}


def test_top_logprobs_reach_the_request_body_and_the_recorded_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    argv = base_argv(
        tmp_path,
        "--profile",
        "openrouter",
        "--mode",
        DECODE_MODE_AUTOREGRESSIVE,
        "--top-logprobs",
        "4",
    )

    assert invoke(argv) == 0
    body = json.loads(FakeTransport.requests[0].body)
    assert (body["logprobs"], body["top_logprobs"]) == (True, 4)
    (record,) = (tmp_path / "results").rglob("record.json")
    command = json.loads(record.read_text())["command"]["argv"]
    assert command[command.index("--top-logprobs") + 1] == "4"


def test_an_out_of_range_top_logprobs_is_refused_before_any_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = invoke(
        base_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--top-logprobs",
            "21",
        )
    )
    assert code != 0
    assert "top_logprobs must be an integer from 1 to 20" in capsys.readouterr().err


def test_provider_route_and_max_prices_reach_the_request_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)

    assert (
        invoke(
            base_argv(
                tmp_path,
                "--profile",
                "openrouter",
                "--mode",
                DECODE_MODE_AUTOREGRESSIVE,
                "--route-provider",
                "z-ai/fp8",
                "--disable-provider-fallbacks",
                "--require-provider-parameters",
                "--max-provider-prompt-price",
                "1.4",
                "--max-provider-completion-price",
                "4.4",
            )
        )
        == 0
    )
    assert json.loads(FakeTransport.requests[0].body)["provider"] == {
        "order": ["z-ai/fp8"],
        "allow_fallbacks": False,
        "require_parameters": True,
        "max_price": {"prompt": 1.4, "completion": 4.4},
    }


def test_missing_matrix_manifest_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = invoke(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(tmp_path / "nope.json"),
            "--output-dir",
            str(tmp_path / "results"),
            "--model-id",
            "z-ai/glm-5.3",
            "--profile",
            "openrouter",
        ]
    )
    assert code == 1
    assert "Failed to load matrix manifest" in capsys.readouterr().err


# --- Secret containment ------------------------------------------------------


def test_there_is_no_api_key_flag(tmp_path: Path) -> None:
    """A credential must never be accepted as a command argument."""
    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                "workloads",
                "run-api",
                "--matrix",
                str(tmp_path / "manifest.json"),
                "--output-dir",
                str(tmp_path / "results"),
                "--model-id",
                "z-ai/glm-5.3",
                "--api-key",
                API_KEY,
            ]
        )
    assert excinfo.value.code == 2


def test_an_endpoint_query_holding_the_key_is_refused_before_it_is_hashed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A secret-shaped query key is refused, and nothing derived is written.

    Only query *keys* are recorded, but every query *value* is folded into
    the plan's config hash as its sha256. A redactor cannot undo a hash, so
    the pre-flight has to refuse before the plan is built rather than
    relying on the value being withheld.
    """
    monkeypatch.setenv(ENV_VAR, API_KEY)
    code = invoke(
        base_argv(
            tmp_path,
            "--provider",
            "leaky",
            "--endpoint",
            f"https://openrouter.ai/api/v1/chat/completions?token={API_KEY}",
            "--api-key-env",
            ENV_VAR,
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        )
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "looks like a credential" in captured.err
    assert API_KEY not in captured.out
    assert API_KEY not in captured.err


@pytest.mark.parametrize("flag", ["--budget-plan", "--budget-ledger"])
def test_a_credential_in_a_budget_path_is_refused_before_any_file_or_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    matrix = build_matrix(tmp_path)
    output = tmp_path / "results"
    safe_plan = tmp_path / "budget-plan.json"
    safe_ledger = tmp_path / "budget-ledger.json"
    values = {
        "--budget-plan": safe_plan,
        "--budget-ledger": safe_ledger,
    }
    values[flag] = tmp_path / f"private-{API_KEY}.json"

    code, out, err = run_main(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(matrix),
            "--output-dir",
            str(output),
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--budget-plan",
            str(values["--budget-plan"]),
            "--budget-ledger",
            str(values["--budget-ledger"]),
            "--budget-request-id",
            "one",
        ]
    )

    assert code == 1
    assert API_KEY not in out
    assert API_KEY not in err
    assert flag in err
    assert not output.exists()


def test_budget_error_detail_is_credential_scrubbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    matrix = build_matrix(tmp_path)
    ledger = tmp_path / "budget-ledger.json"
    plan = tmp_path / "budget-plan.json"

    def fail_read(*_args: Any, **_kwargs: Any) -> None:
        raise cli.BudgetError(f"provider echoed {API_KEY}")

    monkeypatch.setattr(cli.BudgetPlan, "read", fail_read)

    code, out, err = run_main(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(matrix),
            "--output-dir",
            str(tmp_path / "results"),
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--run-id",
            "structured-json-profile-extraction-2k-autoregressive",
            "--budget-plan",
            str(plan),
            "--budget-ledger",
            str(ledger),
            "--budget-request-id",
            "one",
        ]
    )

    assert code == 1
    assert API_KEY not in out
    assert API_KEY not in err
    assert "[REDACTED]" in err


def test_an_innocuous_query_key_holding_the_key_is_also_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The key check does not depend on the query key looking suspicious.

    A dry run that green-lights what the real run refuses is worse than no
    pre-flight at all, so this must be blocked rather than ready.
    """
    monkeypatch.setenv(ENV_VAR, API_KEY)
    code = invoke(
        base_argv(
            tmp_path,
            "--provider",
            "azure-like",
            "--endpoint",
            f"https://openrouter.ai/api/v1/chat/completions?deployment={API_KEY}",
            "--api-key-env",
            ENV_VAR,
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        )
    )
    assert code == 2
    captured = capsys.readouterr()
    assert API_KEY not in captured.out
    assert API_KEY not in captured.err

    written = (tmp_path / "results" / "api_request_plan.json").read_text(
        encoding="utf-8"
    )
    assert API_KEY not in written
    row = json.loads(written)["rows"][0]
    assert row["status"] == "blocked"
    assert row["api_binding_hash"] is None
    assert any("refusing to run" in blocker for blocker in row["blockers"])


def test_an_innocuous_endpoint_query_records_neither_key_nor_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan keeps the shape of the query and none of its content.

    The collector redacts the key alongside the value, so only the number
    of parameters survives. A key is provider- or user-chosen and can name
    a tenant, a deployment or an account, which is worth as little in an
    artifact as the value beside it.
    """
    monkeypatch.setenv(ENV_VAR, API_KEY)
    code = invoke(
        base_argv(
            tmp_path,
            "--provider",
            "azure-like",
            "--endpoint",
            "https://openrouter.ai/api/v1/chat/completions?deployment=prod-eu",
            "--api-key-env",
            ENV_VAR,
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        )
    )
    assert code == 0
    plan = json.loads(capsys.readouterr().out)["rows"][0]["request_plan"]

    # One parameter was present, and that is the whole of what is recorded.
    assert len(plan["endpoint_query_keys"]) == 1
    rendered = json.dumps(plan)
    assert "deployment" not in rendered
    assert "prod-eu" not in rendered


def test_an_invalid_provider_extension_is_reported_not_raised(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``ProviderExtensions`` raises the collector's error type directly.

    It validates in its own constructor, before ``binding.validate()`` can
    translate the failure, and its message quotes the rejected value. An
    uncaught traceback here would print that value unscrubbed.
    """
    code = invoke(
        base_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--provider-request-id",
            "   ",
            "--dry-run",
        )
    )
    assert code == 1
    assert "Failed to configure API workload execution" in capsys.readouterr().err


def test_no_run_artifact_contains_the_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    FakeTransport.chunks = answer_stream(f"the key is {API_KEY}")

    assert (
        invoke(
            base_argv(
                tmp_path,
                "--profile",
                "openrouter",
                "--mode",
                DECODE_MODE_AUTOREGRESSIVE,
            )
        )
        == 0
    )
    for path in sorted((tmp_path / "results").rglob("*")):
        if path.is_file():
            assert API_KEY not in path.read_text(encoding="utf-8", errors="replace")


def test_manifest_is_never_mutated_by_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    matrix_path = build_matrix(tmp_path)
    before = matrix_path.read_text(encoding="utf-8")

    assert (
        invoke(
            [
                "workloads",
                "run-api",
                "--matrix",
                str(matrix_path),
                "--output-dir",
                str(tmp_path / "results"),
                "--model-id",
                "z-ai/glm-5.3",
                "--profile",
                "openrouter",
                "--mode",
                DECODE_MODE_AUTOREGRESSIVE,
            ]
        )
        == 0
    )
    assert matrix_path.read_text(encoding="utf-8") == before
    assert MatrixManifest.read_json(matrix_path).entries


# --- Sentinel containment across both streams --------------------------------
#
# Every test below drives `cli.main`, not the parsed-args shortcut, so the
# credential-flag refusal and the argv scrub that only `main` installs are
# both in force. Each asserts on stdout *and* stderr, because a value that
# is kept out of one and printed to the other has still been disclosed:
# both end up in a terminal, a CI log and a screenshot alike.

_SENTINEL = "sentinel-not-a-real-credential-4471"


def _matrix_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "workloads",
        "run-api",
        "--matrix",
        str(build_matrix(tmp_path)),
        "--output-dir",
        str(tmp_path / "results"),
        *extra,
    ]


@pytest.mark.parametrize(
    "slot",
    ["--provider", "--model-id", "--endpoint", "--api-key-env", "--model-revision"],
)
def test_a_sentinel_in_any_caller_slot_reaches_neither_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slot: str
) -> None:
    """Any slot the caller fills may be holding the credential.

    A key is pasted into whichever slot the caller reached for, not the
    one the threat model expected, so each is checked rather than only
    the obvious two.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)
    argv = _matrix_argv(
        tmp_path,
        "--profile",
        "openrouter",
        "--model-id",
        "z-ai/glm-5.3",
        "--mode",
        DECODE_MODE_AUTOREGRESSIVE,
        "--dry-run",
    )
    argv += [slot, _SENTINEL]

    _, out, err = run_main(argv)

    assert _SENTINEL not in out
    assert _SENTINEL not in err


def test_the_credential_value_itself_reaches_neither_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The configured key is never echoed, even on the happy path."""
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)

    _, out, err = run_main(
        _matrix_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        )
    )

    assert _SENTINEL not in out
    assert _SENTINEL not in err
    # The plan still reports that the variable resolved, without its value.
    assert json.loads(out)["credential_env_var_present"] is True


@pytest.mark.parametrize(
    ("flag", "canonical"),
    [
        ("--api-key", "--api-key"),
        ("--token", "--token"),
        ("--password", "--password"),
        ("--secret", "--secret"),
        ("--API_KEY", "--api-key"),
        ("--Api_Key", "--api-key"),
        ("--accesstoken", "--access-token"),
    ],
)
def test_a_credential_flag_on_run_api_is_refused_without_echoing_anything(
    tmp_path: Path, flag: str, canonical: str
) -> None:
    """`run-api` inherits the refusal, and answers with its own spelling.

    A flag that happens to match how this program spells it is named
    because that spelling is a program literal, not because the caller
    typed it. A spelling the program did not define is caller text and
    never appears.
    """
    code, out, err = run_main(
        _matrix_argv(
            tmp_path, "--profile", "openrouter", "--model-id", "m", flag, _SENTINEL
        )
    )

    assert code == 2
    assert _SENTINEL not in out + err
    assert canonical in err
    if flag != canonical:
        assert flag not in out + err
    assert "--api-key-env" in err


def test_an_unparsable_value_is_not_quoted_back_by_argparse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """argparse echoes a rejected value verbatim unless it is scrubbed.

    ``--request-timeout`` takes a float, so a credential landing there is
    a type error, and the type error is formatted from the value.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-but-present")
    code, out, err = run_main(
        _matrix_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--request-timeout",
            _SENTINEL,
        )
    )

    assert code == 2
    assert _SENTINEL not in out + err


def test_an_unknown_subcommand_argument_is_not_quoted_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-but-present")
    code, out, err = run_main(
        _matrix_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            f"--not-a-real-flag={_SENTINEL}",
        )
    )

    assert code == 2
    assert _SENTINEL not in out + err


def test_a_provider_echoing_the_key_leaks_it_to_neither_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hostile or careless provider cannot launder the key back out."""
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    FakeTransport.chunks = answer_stream(f"your key is {_SENTINEL}")

    _, out, err = run_main(
        _matrix_argv(
            tmp_path,
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
        )
    )

    assert _SENTINEL not in out
    assert _SENTINEL not in err
    for path in sorted((tmp_path / "results").rglob("*")):
        if path.is_file():
            assert _SENTINEL not in path.read_text(encoding="utf-8", errors="replace")


@pytest.mark.parametrize("slot", ["--output-dir", "--matrix"])
def test_a_credential_in_a_path_is_refused_before_anything_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slot: str
) -> None:
    """A path is the one place a redactor can never reach.

    Creating the directory writes the value into the filesystem itself,
    where it outlives the process and reaches backups and shell
    completion. So the refusal has to come before any planning, any
    mkdir and any diagnostic, not from the collector's own preflight,
    which a row only reaches after the output directory exists.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)
    root = tmp_path / "root"
    root.mkdir()
    poisoned = str(root / f"{_SENTINEL}-path")

    argv = [
        "workloads",
        "run-api",
        "--matrix",
        str(build_matrix(tmp_path)),
        "--output-dir",
        str(tmp_path / "results"),
        "--profile",
        "openrouter",
        "--model-id",
        "z-ai/glm-5.3",
        "--dry-run",
    ]
    argv[argv.index(slot) + 1] = poisoned

    code, out, err = run_main(argv)

    assert code == 1
    assert "refusing to run" in err
    assert _SENTINEL not in out + err
    # Nothing named after the credential was created anywhere.
    assert list(root.iterdir()) == []
    assert not any(_SENTINEL in str(path) for path in tmp_path.rglob("*"))


def test_a_credential_in_a_path_is_refused_before_the_network_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same refusal on the execution path, not only under --dry-run."""
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)
    root = tmp_path / "root"
    root.mkdir()

    code, out, err = run_main(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(build_matrix(tmp_path)),
            "--output-dir",
            str(root / f"{_SENTINEL}-results"),
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
        ]
    )

    assert code == 1
    assert _SENTINEL not in out + err
    assert list(root.iterdir()) == []
    # The autouse fixture leaves an exploding transport installed, so
    # reaching the network would have failed the test outright.


def test_a_path_without_the_credential_still_reports_its_error_scrubbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard is narrow: an ordinary bad path still gets a diagnostic."""
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)

    code, out, err = run_main(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(tmp_path / "no-such-manifest.json"),
            "--output-dir",
            str(tmp_path / "results"),
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
        ]
    )

    assert code == 1
    assert "Failed to load matrix manifest" in err
    assert _SENTINEL not in out + err


def test_the_credential_value_is_scrubbed_using_the_profile_resolved_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The env var name is resolved from the profile, not read off the flag.

    ``--api-key-env`` is left unset here, so reading the flag alone yields
    ``None`` and the credential redactor is handed nothing to look for.
    Only the profile-resolved name makes it fire.

    The sentinel has to reach the diagnostic from somewhere other than
    argv, or the argv scrub would remove it regardless and the test would
    pass without the resolution ever mattering. So the manifest read is
    made to raise an error carrying the environment value, which is the
    shape of a library that echoes what it was handed.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)

    def exploding_read(path: Any) -> Any:
        raise OSError(f"upstream library echoed the value {_SENTINEL} back")

    monkeypatch.setattr(cli.MatrixManifest, "read_json", staticmethod(exploding_read))

    code, out, err = run_main(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(tmp_path / "manifest.json"),
            "--output-dir",
            str(tmp_path / "results"),
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
        ]
    )

    assert code == 1
    assert "Failed to load matrix manifest" in err
    assert _SENTINEL not in out + err


@pytest.mark.parametrize(
    ("argv_extra", "expected"),
    [
        (["--api-key-env", "EXPLICIT_VAR"], "EXPLICIT_VAR"),
        (["--profile", "openrouter"], "OPENROUTER_API_KEY"),
        (["--profile", "z.ai"], "ZAI_API_KEY"),
        # An explicit flag beats the profile default.
        (["--profile", "openrouter", "--api-key-env", "EXPLICIT_VAR"], "EXPLICIT_VAR"),
        # Neither given: there is no name to resolve, and that is not an error.
        ([], None),
    ],
)
def test_effective_api_key_env_resolves_every_combination(
    tmp_path: Path, argv_extra: list[str], expected: str | None
) -> None:
    """Unit coverage for the resolution itself, including the empty case."""
    args = cli.build_parser().parse_args(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(tmp_path / "manifest.json"),
            "--output-dir",
            str(tmp_path / "results"),
            "--model-id",
            "z-ai/glm-5.3",
            *argv_extra,
        ]
    )

    assert cli._effective_api_key_env(args) == expected


def test_a_non_utf8_manifest_is_reported_not_crashed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A manifest is a file, and a file can be corrupt.

    ``UnicodeDecodeError`` is neither an ``OSError`` nor a
    ``MatrixSchemaError``, so a manifest that is not valid UTF-8 escaped
    the handler and reached the caller as a traceback.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"\xff\xfe\x00 not valid utf-8")

    code, out, err = run_main(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(manifest),
            "--output-dir",
            str(tmp_path / "results"),
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--dry-run",
        ]
    )

    assert code == 1
    assert "Failed to load matrix manifest" in err
    assert _SENTINEL not in out + err


def _manifest_with_run_id(tmp_path: Path, run_id: str) -> Path:
    """Write a matrix manifest whose first row carries ``run_id``."""
    matrix_path = build_matrix(tmp_path)
    payload = json.loads(matrix_path.read_text(encoding="utf-8"))
    for entry in payload["entries"]:
        if entry["decode_mode"] == DECODE_MODE_AUTOREGRESSIVE:
            entry["run_id"] = run_id
            break
    matrix_path.write_text(json.dumps(payload), encoding="utf-8")
    return matrix_path


def test_a_credential_in_a_manifest_run_id_never_reaches_a_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal must not print the value it refused.

    A key shaped like an ordinary identifier passes the path-component
    rules, so the credential branch is the only one that fires. Rendering
    the row's own run_id then put the key on stdout, which is precisely
    what declining to create the directory was protecting against. The
    CLI guard cannot help here: it inspects the flags, and this value came
    from the manifest.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)

    code, out, err = run_main(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(_manifest_with_run_id(tmp_path, _SENTINEL)),
            "--output-dir",
            str(tmp_path / "results"),
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
        ]
    )

    assert code == 1
    assert "[FAILED]" in out
    assert _SENTINEL not in out
    assert _SENTINEL not in err
    assert not (tmp_path / "results").exists()


def test_a_credential_in_a_manifest_run_id_is_withheld_from_the_dry_run_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", _SENTINEL)

    code, out, err = run_main(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(_manifest_with_run_id(tmp_path, _SENTINEL)),
            "--output-dir",
            str(tmp_path / "results"),
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        ]
    )

    assert code == 2
    assert _SENTINEL not in out + err
    row = json.loads(out)["rows"][0]
    # Withheld structurally by the refusal, rather than only by the
    # whole-document redactor that would otherwise have caught it.
    assert row["run_id"] == "[REJECTED]"


def test_an_unsafe_manifest_run_id_is_withheld_from_the_dry_run_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A traversal string is the caller's own, but it is still withheld.

    The plan withholds the rejected value whatever it turned out to be,
    rather than deciding case by case which rejected values are safe to
    repeat.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "present-but-unused")

    code, out, _ = run_main(
        [
            "workloads",
            "run-api",
            "--matrix",
            str(_manifest_with_run_id(tmp_path, "../escaped")),
            "--output-dir",
            str(tmp_path / "results"),
            "--profile",
            "openrouter",
            "--model-id",
            "z-ai/glm-5.3",
            "--mode",
            DECODE_MODE_AUTOREGRESSIVE,
            "--dry-run",
        ]
    )

    assert code == 2
    assert "../escaped" not in out
    row = json.loads(out)["rows"][0]
    assert row["run_id"] == "[REJECTED]"
    assert row["status"] == "blocked"


# --- README local-server quickstart -----------------------------------------

README = Path(__file__).resolve().parents[2] / "README.md"
LOCAL_QUICKSTART_HEADING = "### Measure a model on a local server"


def _local_quickstart_blocks() -> tuple[str, str]:
    """The section's bash commands and its sample ``run-api`` output."""
    section = README.read_text(encoding="utf-8").split(LOCAL_QUICKSTART_HEADING)[1]
    section = section.split("\n## ", 1)[0]
    commands = section.split("```bash\n", 1)[1].split("\n```", 1)[0]
    sample = section.split("```text\n", 1)[1].split("\n```", 1)[0]
    return commands, sample


def test_readme_local_quickstart_runs_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every README command parses against the real CLI and runs to exit 0.

    Only the server is faked, so a renamed flag, a changed default or a new
    output format breaks this test instead of the documentation.
    """
    commands, sample = _local_quickstart_blocks()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)

    subcommands = []
    for line in commands.replace("\\\n", " ").splitlines():
        argv = shlex.split(line)
        if not argv or argv[:2] == ["ollama", "pull"]:
            continue
        if argv[0] == "export":
            name, _, value = argv[1].partition("=")
            monkeypatch.setenv(name, value)
            continue
        assert argv[:3] == ["uv", "run", "llmtracefx-optimizer"], line
        assert invoke(argv[3:]) == 0, line
        subcommands.append(argv[3:5])

    assert subcommands == [
        ["workloads", "generate-matrix"],
        ["workloads", "run-api"],
        ["workloads", "summarize"],
    ]
    assert len(FakeTransport.requests) == 2
    assert {urlsplit(r.url).hostname for r in FakeTransport.requests} == {"localhost"}
    printed = capsys.readouterr().out.splitlines()
    for expected in sample.splitlines():
        assert expected in printed


# --- Engine settings capture -------------------------------------------------

SELF_HOSTED = "https://vllm.internal.example/v1/chat/completions"
VLLM_METRICS = (
    b"# TYPE vllm:cache_config_info gauge\n"
    b'vllm:cache_config_info{block_size="16",enable_prefix_caching="True",'
    b'engine="0"} 1\n'
)


class EngineRoutingTransport:
    """Serves vLLM's metrics beside the chat route; /version is absent."""

    requests: list[HTTPRequest] = []

    def open_stream(self, request: HTTPRequest) -> FakeResponse:
        EngineRoutingTransport.requests.append(request)
        path = urlsplit(request.url).path
        if path == "/metrics":
            return FakeResponse([VLLM_METRICS])
        if path == "/version":
            return FakeResponse([b""], status_code=404)
        return FakeResponse(answer_stream(GOOD_JSON_ANSWER))


def self_hosted_argv(tmp_path: Path, *extra: str) -> list[str]:
    return base_argv(
        tmp_path,
        "--provider",
        "self-hosted",
        "--endpoint",
        SELF_HOSTED,
        "--api-key-env",
        ENV_VAR,
        "--mode",
        DECODE_MODE_AUTOREGRESSIVE,
        *extra,
    )


@pytest.mark.parametrize("probe", ["vllm", "sglang"])
def test_usage_is_opt_in_even_when_probing_a_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: str
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    argv = self_hosted_argv(tmp_path, "--engine-probe", probe, "--dry-run")
    code, out, err = run_main(argv)
    assert code == 0
    default = json.loads(out)["rows"][0]["request_plan"]
    assert "stream_options" not in default["request_parameters"]
    assert "--stream-include-usage" in err

    code, out, err = run_main([*argv, "--stream-include-usage"])
    assert code == 0
    opted_in = json.loads(out)["rows"][0]["request_plan"]
    assert opted_in["request_parameters"]["stream_options"] == {"include_usage": True}
    assert opted_in["config_hash"] != default["config_hash"]
    assert "--stream-include-usage" not in err


def test_stream_usage_reaches_the_request_and_invalidates_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UsageTransport(FakeTransport):
        def open_stream(self, request: HTTPRequest) -> FakeResponse:
            FakeTransport.requests.append(request)
            chunks = answer_stream(GOOD_JSON_ANSWER)[:1]
            chunks.append(
                sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            )
            if json.loads(request.body).get("stream_options", {}).get("include_usage"):
                chunks.append(
                    sse(
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 37,
                                "completion_tokens": 9,
                                "total_tokens": 46,
                            },
                        }
                    )
                )
            return FakeResponse([*chunks, b"data: [DONE]\n\n"])

    monkeypatch.setenv(ENV_VAR, API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", UsageTransport)
    argv = self_hosted_argv(tmp_path)
    assert invoke(argv) == 0
    assert "stream_options" not in json.loads(FakeTransport.requests[0].body)

    (path,) = (tmp_path / "results" / "runs").glob("*/final_record.json")
    counts = ("input_tokens", "context_tokens", "generated_tokens")
    default = json.loads(path.read_text(encoding="utf-8"))
    assert [default["tokens"][key] for key in counts] == [None, None, None]

    argv.append("--stream-include-usage")
    assert invoke(argv) == 0
    assert len(FakeTransport.requests) == 2
    body = json.loads(FakeTransport.requests[-1].body)
    assert body["stream_options"] == {"include_usage": True}
    record = json.loads(path.read_text(encoding="utf-8"))
    assert "--stream-include-usage" in record["command"]["argv"]
    assert [record["tokens"][key] for key in counts] == [37, 37, 9]

    assert invoke(argv) == 0
    assert len(FakeTransport.requests) == 2, "an unchanged request should resume"


def test_dry_run_plan_names_the_engine_capture_without_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    declared = tmp_path / "engine.json"
    declared.write_text('{"tensor_parallel_size": 2}', encoding="utf-8")
    code = invoke(
        self_hosted_argv(
            tmp_path,
            "--engine-probe",
            "vllm",
            "--engine-config",
            str(declared),
            "--dry-run",
        )
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["engine_capture"] == {
        "probe": "vllm",
        "probe_paths": ["/metrics", "/version"],
        "declared_keys": ["tensor_parallel_size"],
    }


def test_a_bad_engine_config_is_refused_before_any_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    declared = tmp_path / "engine.json"
    declared.write_text('{"hf_token": "abc"}', encoding="utf-8")
    code, stdout, stderr = run_main(
        self_hosted_argv(tmp_path, "--engine-config", str(declared))
    )
    assert code == 1
    assert "names a credential" in stderr
    assert "abc" not in stderr + stdout
    assert not (tmp_path / "results").exists()


def test_a_probe_that_fails_up_front_stops_the_run_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    # Every request answers with the chat stream, which is no metrics page.
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    code = invoke(self_hosted_argv(tmp_path, "--engine-probe", "vllm"))
    assert code == 1
    assert (
        "--engine-probe vllm failed before any request was sent"
        in capsys.readouterr().err
    )
    assert [urlsplit(r.url).path for r in FakeTransport.requests] == ["/metrics"]
    assert not list((tmp_path / "results").glob("runs/*/final_record.json"))
    assert not list((tmp_path / "results").glob("runs/*/verification.json"))


def test_a_finished_run_rerun_with_a_probe_resumes_without_probing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FakeTransport)
    assert invoke(self_hosted_argv(tmp_path)) == 0
    capsys.readouterr()

    # The server is gone now; a probe would explode, and none is sent.
    monkeypatch.setattr(cli, "UrllibStreamingTransport", ExplodingTransport)
    assert invoke(self_hosted_argv(tmp_path, "--engine-probe", "vllm")) == 0
    assert "[SKIPPED]" in capsys.readouterr().out


class FlakyEngineTransport:
    """Serves the metrics page only on the first read."""

    requests: list[HTTPRequest] = []

    def open_stream(self, request: HTTPRequest) -> FakeResponse:
        FlakyEngineTransport.requests.append(request)
        path = urlsplit(request.url).path
        if path == "/metrics":
            served = sum(
                urlsplit(r.url).path == "/metrics"
                for r in FlakyEngineTransport.requests
            )
            if served == 1:
                return FakeResponse([VLLM_METRICS])
            return FakeResponse([b""], status_code=503)
        if path == "/version":
            return FakeResponse([b""], status_code=404)
        return FakeResponse(answer_stream(GOOD_JSON_ANSWER))


def test_only_the_first_capture_can_stop_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    FlakyEngineTransport.requests = []
    monkeypatch.setattr(cli, "UrllibStreamingTransport", FlakyEngineTransport)
    output_dir = tmp_path / "two-row-matrix"
    write_matrix(
        generate_matrix(
            model_id="local/test-model",
            model_family="qwen3_next",
            output_dir=str(output_dir),
            workloads=(STRUCTURED_JSON_PROFILE_EXTRACTION,),
            context_tiers=(ContextTier.TIER_2K, ContextTier.TIER_8K),
            mtp_depths=(2,),
        )
    )
    argv = self_hosted_argv(tmp_path, "--engine-probe", "vllm")
    argv[argv.index("--matrix") + 1] = str(output_dir / "manifest.json")
    assert invoke(argv) == 0

    chats = [r for r in FlakyEngineTransport.requests if r.url == SELF_HOSTED]
    assert len(chats) == 2
    engines = sorted(
        (
            json.loads(path.read_text(encoding="utf-8"))["engine"]
            for path in (tmp_path / "results" / "runs").glob("*/final_record.json")
        ),
        key=lambda engine: engine["error"] is not None,
    )
    assert [engine["error"] for engine in engines] == [
        None,
        "GET /metrics answered HTTP 503",
    ]


def test_a_probed_run_records_the_engine_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_VAR, API_KEY)
    EngineRoutingTransport.requests = []
    monkeypatch.setattr(cli, "UrllibStreamingTransport", EngineRoutingTransport)
    assert invoke(self_hosted_argv(tmp_path, "--engine-probe", "vllm")) == 0

    # Just before the row's request, and nowhere else.
    assert [urlsplit(r.url).path for r in EngineRoutingTransport.requests] == [
        "/metrics",
        "/version",
        "/v1/chat/completions",
    ]
    record = json.loads(
        next((tmp_path / "results" / "runs").glob("*/final_record.json")).read_text(
            encoding="utf-8"
        )
    )
    assert record["engine"] == {
        "probe": "vllm",
        "settings": {"block_size": 16, "enable_prefix_caching": True},
        "declared_keys": [],
        "observed": {},
        "error": None,
    }
