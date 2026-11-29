"""Tests for deterministic workload evaluators."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from llmtracefx.optimizer.collectors.openai_api import ToolCall
from llmtracefx.optimizer.workloads import evaluators
from llmtracefx.optimizer.workloads.catalog import (
    CODE_COMPLETION_PALINDROME,
    PROSE_REASONING_TRAIN_PROBLEM,
    STRUCTURED_JSON_PROFILE_EXTRACTION,
)
from llmtracefx.optimizer.workloads.evaluators import (
    evaluate_code_completion,
    evaluate_json_schema,
    evaluate_needle_at_depth,
    evaluate_prose_reasoning,
    evaluate_structured_json,
    evaluate_tool_call,
    evaluate_workload,
)
from llmtracefx.optimizer.workloads.json_schema_subset import (
    JSONSchemaSubsetError,
    check_schema,
    validate,
)
from llmtracefx.optimizer.workloads.schema import (
    CodeCompletionSpec,
    JSONSchemaSpec,
    NeedleAtDepthSpec,
    ToolCallSpec,
    Workload,
    WorkloadCategory,
)

# --- Code completion -----------------------------------------------------

_CORRECT_PALINDROME_COMPLETION = (
    "def is_palindrome(text: str) -> bool:\n"
    '    """Return True if text is a palindrome, ignoring case and spaces."""\n'
    "    cleaned = text.lower().replace(' ', '')\n"
    "    return cleaned == cleaned[::-1]\n"
)

_WRONG_PALINDROME_COMPLETION = (
    "def is_palindrome(text: str) -> bool:\n"
    '    """Return True if text is a palindrome, ignoring case and spaces."""\n'
    "    return False\n"
)


def test_evaluate_code_completion_passes_correct_completion():
    outcome = evaluate_code_completion(
        CODE_COMPLETION_PALINDROME.spec, _CORRECT_PALINDROME_COMPLETION
    )
    assert outcome.success is True
    assert outcome.quality_score == 1.0
    assert outcome.quality_metric == "unit_test_pass"
    assert outcome.notes is None


def test_evaluate_code_completion_fails_wrong_completion():
    outcome = evaluate_code_completion(
        CODE_COMPLETION_PALINDROME.spec, _WRONG_PALINDROME_COMPLETION
    )
    assert outcome.success is False
    assert outcome.quality_score == 0.0
    assert outcome.notes


def test_evaluate_code_completion_strips_markdown_fence():
    fenced = f"```python\n{_CORRECT_PALINDROME_COMPLETION}```"
    outcome = evaluate_code_completion(CODE_COMPLETION_PALINDROME.spec, fenced)
    assert outcome.success is True


def test_evaluate_code_completion_fails_on_syntax_error():
    outcome = evaluate_code_completion(
        CODE_COMPLETION_PALINDROME.spec, "def is_palindrome(text: str -> bool:\n"
    )
    assert outcome.success is False
    assert outcome.quality_score == 0.0


def test_evaluate_code_completion_times_out_on_infinite_loop():
    infinite = "def is_palindrome(text: str) -> bool:\n    while True:\n        pass\n"
    outcome = evaluate_code_completion(
        CODE_COMPLETION_PALINDROME.spec, infinite, timeout_seconds=0.5
    )
    assert outcome.success is False
    assert "timed out" in outcome.notes


def test_evaluate_code_completion_timeout_survives_invalid_output():
    invalid_output_then_hang = (
        "import os\n" "import time\n" "os.write(1, b'\\xff')\n" "time.sleep(60)\n"
    )

    outcome = evaluate_code_completion(
        CODE_COMPLETION_PALINDROME.spec,
        invalid_output_then_hang,
        timeout_seconds=0.2,
    )

    assert outcome.success is False
    assert "timed out" in outcome.notes


# --- Code completion sandboxing: cwd, environment, resource limits --------


def test_evaluate_code_completion_isolates_cwd_from_the_caller(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = CodeCompletionSpec(
        function_stub="def f() -> None:\n    pass\n",
        test_code="",
        entry_point="f",
    )
    completion = (
        "def f() -> None:\n"
        "    with open('leaked.txt', 'w') as handle:\n"
        "        handle.write('leaked')\n"
        "\n"
        "f()\n"
    )
    outcome = evaluate_code_completion(spec, completion)
    assert outcome.success is True
    # The candidate's relative file write must land in its own ephemeral
    # temp directory, never in the caller's (here, the test's) cwd.
    assert not (tmp_path / "leaked.txt").exists()


def test_evaluate_code_completion_does_not_expose_parent_secrets(monkeypatch):
    monkeypatch.setenv("LLMTRACEFX_TEST_FAKE_SECRET", "super-secret-value")
    spec = CodeCompletionSpec(
        function_stub="def f() -> None:\n    pass\n",
        test_code=(
            "import os\nassert os.environ.get('LLMTRACEFX_TEST_FAKE_SECRET') is None\n"
        ),
        entry_point="f",
    )
    completion = "def f() -> None:\n    pass\n"
    outcome = evaluate_code_completion(spec, completion)
    assert outcome.success is True


def test_evaluate_code_completion_minimal_env_is_a_strict_allowlist():
    env = evaluators._minimal_subprocess_env()
    assert set(env).issubset(set(evaluators._ALLOWED_SUBPROCESS_ENV_VARS))


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX-only resource limits; not enforced on Windows (see module docstring)",
)
def test_evaluate_code_completion_posix_cpu_limit_kills_busy_loop(monkeypatch):
    # Lower the CPU ceiling for this test only so it stays fast; the
    # wall-clock timeout passed below is deliberately much larger so a
    # pass here proves the RLIMIT_CPU kill fired, not the ordinary
    # subprocess timeout path already covered above.
    monkeypatch.setattr(evaluators, "_MAX_CPU_SECONDS", 1)
    spec = CodeCompletionSpec(
        function_stub="def f() -> None:\n    pass\n",
        test_code="",
        entry_point="f",
    )
    busy_loop = "x = 0\nwhile True:\n    x += 1\n"

    started = time.perf_counter()
    outcome = evaluate_code_completion(spec, busy_loop, timeout_seconds=15.0)
    elapsed = time.perf_counter() - started

    assert outcome.success is False
    assert elapsed < 15.0


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX-only resource limits; not enforced on Windows (see module docstring)",
)
def test_evaluate_code_completion_posix_file_size_limit_kills_large_write(monkeypatch):
    monkeypatch.setattr(evaluators, "_MAX_FILE_SIZE_BYTES", 1024)
    spec = CodeCompletionSpec(
        function_stub="def f() -> None:\n    pass\n",
        test_code="",
        entry_point="f",
    )
    oversized_write = (
        "def f() -> None:\n"
        "    pass\n"
        "\n"
        "with open('big.bin', 'wb') as handle:\n"
        "    handle.write(b'x' * (10 * 1024 * 1024))\n"
    )
    outcome = evaluate_code_completion(spec, oversized_write)
    assert outcome.success is False


def test_terminate_candidate_process_falls_back_when_killpg_is_not_permitted(
    monkeypatch,
):
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(evaluators, "_IS_POSIX", True)
    monkeypatch.setattr(
        evaluators.os,
        "killpg",
        lambda *_: (_ for _ in ()).throw(PermissionError),
    )
    monkeypatch.setattr(
        evaluators, "_process_ids_in_group", lambda process_group_id: (41, 42)
    )
    monkeypatch.setattr(
        evaluators.os, "kill", lambda pid, signal: killed.append((pid, signal))
    )

    warning = evaluators._terminate_candidate_process(object(), process_group_id=40)

    assert killed == [(41, evaluators.signal.SIGKILL), (42, evaluators.signal.SIGKILL)]
    assert warning == evaluators._PROCESS_TERMINATION_PERMISSION_WARNING


def test_evaluate_code_completion_bounds_held_pipes_after_permission_denial(
    monkeypatch,
):
    class HeldPipeProcess:
        pid = 40
        args = [sys.executable, "candidate.py"]
        returncode = None

        def __init__(self):
            self.communicate_timeouts = []

        def communicate(self, timeout=None):
            self.communicate_timeouts.append(timeout)
            raise subprocess.TimeoutExpired(self.args, timeout)

    process = HeldPipeProcess()
    monkeypatch.setattr(evaluators, "_IS_POSIX", True)
    monkeypatch.setattr(evaluators.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(
        evaluators.os,
        "killpg",
        lambda *_: (_ for _ in ()).throw(PermissionError),
    )
    monkeypatch.setattr(
        evaluators, "_process_ids_in_group", lambda process_group_id: (41,)
    )
    monkeypatch.setattr(
        evaluators.os,
        "kill",
        lambda *_: (_ for _ in ()).throw(PermissionError),
    )

    started = time.perf_counter()
    outcome = evaluate_code_completion(
        CodeCompletionSpec(
            function_stub="def f() -> None:\n    pass\n",
            test_code="",
            entry_point="f",
        ),
        "def f() -> None:\n    pass\n",
        timeout_seconds=0.5,
    )
    elapsed = time.perf_counter() - started

    assert process.communicate_timeouts == [
        0.5,
        evaluators._POST_TERMINATION_GRACE_SECONDS,
    ]
    assert elapsed < evaluators._POST_TERMINATION_GRACE_SECONDS
    assert outcome.success is False
    assert outcome.notes == (
        "candidate completion timed out after 0.5s; "
        f"{evaluators._PROCESS_TERMINATION_PERMISSION_WARNING}"
    )


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX-only process-group containment",
)
def test_evaluate_code_completion_timeout_kills_descendants(tmp_path):
    child_pid_path = tmp_path / "child.pid"
    spec = CodeCompletionSpec(
        function_stub="def f() -> None:\n    pass\n",
        test_code="",
        entry_point="f",
    )
    completion = (
        "import subprocess\n"
        "import sys\n"
        "import time\n"
        f"pid_path = {str(child_pid_path)!r}\n"
        "child = subprocess.Popen([\n"
        "    sys.executable,\n"
        "    '-c',\n"
        "    'import time; time.sleep(60)',\n"
        "])\n"
        "with open(pid_path, 'w') as handle:\n"
        "    handle.write(str(child.pid))\n"
        "time.sleep(60)\n"
    )

    outcome = evaluate_code_completion(spec, completion, timeout_seconds=0.5)

    assert outcome.success is False
    assert "timed out" in outcome.notes
    child_pid = int(child_pid_path.read_text())
    deadline = time.time() + 2
    while time.time() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        subprocess.run(
            [sys.executable, "-c", f"import os; os.kill({child_pid}, 9)"],
            check=False,
        )
        pytest.fail("candidate descendant survived evaluator timeout")


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX-only process-group containment",
)
def test_evaluate_code_completion_kills_descendants_after_parent_exits(tmp_path):
    marker_path = tmp_path / "descendant-finished.txt"
    spec = CodeCompletionSpec(
        function_stub="def f() -> None:\n    pass\n",
        test_code="",
        entry_point="f",
    )
    child_script = (
        "import time; "
        "time.sleep(0.5); "
        f"open({str(marker_path)!r}, 'w').write('done')"
    )
    completion = (
        "import subprocess\n"
        "import sys\n"
        "subprocess.Popen(\n"
        f"    [sys.executable, '-c', {child_script!r}],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        "    close_fds=True,\n"
        ")\n"
    )

    outcome = evaluate_code_completion(spec, completion, timeout_seconds=5)

    assert outcome.success is True
    time.sleep(0.8)
    assert not marker_path.exists()


def test_evaluate_code_completion_ordinary_completion_still_evaluates_after_sandboxing():
    outcome = evaluate_code_completion(
        CODE_COMPLETION_PALINDROME.spec, _CORRECT_PALINDROME_COMPLETION
    )
    assert outcome.success is True
    assert outcome.quality_score == 1.0


# --- Structured JSON -------------------------------------------------------


def test_evaluate_structured_json_passes_exact_fields():
    response = '{"name": "Priya Nakamura", "age": 34, "is_active": true}'
    outcome = evaluate_structured_json(
        STRUCTURED_JSON_PROFILE_EXTRACTION.spec, response
    )
    assert outcome.success is True
    assert outcome.quality_score == 1.0


def test_evaluate_structured_json_tolerates_surrounding_prose():
    response = 'Here you go:\n{"name": "Priya", "age": 34, "is_active": true}\nDone.'
    outcome = evaluate_structured_json(
        STRUCTURED_JSON_PROFILE_EXTRACTION.spec, response
    )
    assert outcome.success is True


def test_evaluate_structured_json_reports_missing_field():
    response = '{"name": "Priya", "age": 34}'
    outcome = evaluate_structured_json(
        STRUCTURED_JSON_PROFILE_EXTRACTION.spec, response
    )
    assert outcome.success is False
    assert outcome.quality_score == 2 / 3
    assert "is_active" in outcome.notes


def test_evaluate_structured_json_rejects_wrong_type():
    response = '{"name": "Priya", "age": "34", "is_active": true}'
    outcome = evaluate_structured_json(
        STRUCTURED_JSON_PROFILE_EXTRACTION.spec, response
    )
    assert outcome.success is False
    assert "age" in outcome.notes


def test_evaluate_structured_json_rejects_bool_as_int():
    response = '{"name": "Priya", "age": true, "is_active": true}'
    outcome = evaluate_structured_json(
        STRUCTURED_JSON_PROFILE_EXTRACTION.spec, response
    )
    assert outcome.success is False


def test_evaluate_structured_json_handles_unparseable_response():
    outcome = evaluate_structured_json(
        STRUCTURED_JSON_PROFILE_EXTRACTION.spec, "not json at all"
    )
    assert outcome.success is False
    assert outcome.quality_score == 0.0


def test_evaluate_structured_json_rejects_non_object_root():
    outcome = evaluate_structured_json(
        STRUCTURED_JSON_PROFILE_EXTRACTION.spec, "[1, 2]"
    )
    assert outcome.success is False


@pytest.mark.parametrize(
    "response",
    (
        '{"name": "Priya", "age": ' + "9" * 5000 + ', "is_active": true}',
        '{"name": ' + "[" * 50_000 + "]" * 50_000 + "}",
    ),
    ids=("huge-int", "deep-nesting"),
)
def test_evaluate_structured_json_fails_unbuildable_json_instead_of_raising(
    response,
):
    outcome = evaluate_structured_json(
        STRUCTURED_JSON_PROFILE_EXTRACTION.spec, "Answer: " + response
    )
    assert outcome.success is False
    assert "parseable" in outcome.notes


# --- Needle at depth --------------------------------------------------------

_NEEDLE_SPEC = NeedleAtDepthSpec(
    needle="The vault code is QX-7391-LM.", needle_value="QX-7391-LM", depth=0.25
)


def test_evaluate_needle_at_depth_matches_case_insensitively():
    outcome = evaluate_needle_at_depth(_NEEDLE_SPEC, "The code is qx-7391-lm.")
    assert outcome.success is True
    assert outcome.quality_metric == "needle_value_recall"


def test_evaluate_needle_at_depth_reports_the_depth_on_a_miss():
    outcome = evaluate_needle_at_depth(_NEEDLE_SPEC, "QX-7391")
    assert outcome.success is False
    assert "depth 0.25" in outcome.notes


# --- JSON Schema subset ------------------------------------------------------

_ORDER_SCHEMA = JSONSchemaSpec(
    schema={
        "type": "object",
        "required": ["id", "qty", "paid"],
        "additionalProperties": False,
        "properties": {
            "id": {"type": "string", "minLength": 3, "maxLength": 8},
            "qty": {"type": "integer", "minimum": 1, "maximum": 9},
            "paid": {"enum": [True, False]},
            "tags": {"type": "array", "items": {"enum": ["a", 1]}},
        },
    }
)


@pytest.mark.parametrize(
    "response",
    (
        '{"id": "abc", "qty": 2, "paid": true}',
        '{"id": "abc", "qty": 2.0, "paid": false, "tags": ["a", 1.0]}',
        'Sure:\n```json\n{"id": "abc", "qty": 9, "paid": true}\n```',
    ),
    ids=("plain", "whole-float-is-integer", "fenced"),
)
def test_evaluate_json_schema_accepts_valid_answers(response):
    outcome = evaluate_json_schema(_ORDER_SCHEMA, response)
    assert outcome.success is True
    assert outcome.quality_metric == "json_schema_subset_valid"


@pytest.mark.parametrize(
    ("response", "problem"),
    (
        ('{"id": "abc", "qty": true, "paid": true}', "is boolean, expected integer"),
        ('{"id": "abc", "qty": 2.5, "paid": true}', "expected integer"),
        ('{"id": "abc", "qty": 2, "paid": 1}', "not one of the enum values"),
        (
            '{"id": "abc", "qty": 2, "paid": true, "tags": [true]}',
            "not one of the enum values",
        ),
        ('{"id": "abc", "qty": 2, "paid": true, "x": 1}', "not in the schema"),
        ('{"id": "ab", "qty": 10, "paid": true}', "shorter than minLength 3"),
        ('{"qty": 2, "paid": true}', "'id'"),
        ("not json", "parseable"),
    ),
)
def test_evaluate_json_schema_rejects_invalid_answers(response, problem):
    outcome = evaluate_json_schema(_ORDER_SCHEMA, response)
    assert outcome.success is False
    assert outcome.quality_score == 0.0
    assert problem in outcome.notes


_SCORE_SCHEMA = JSONSchemaSpec(
    schema={
        "type": "object",
        "required": ["score"],
        "properties": {"score": {"type": "number", "minimum": 0}},
    }
)


@pytest.mark.parametrize("value", ("NaN", "Infinity", "1e400"))
def test_evaluate_json_schema_refuses_non_finite_numbers(value):
    outcome = evaluate_json_schema(_SCORE_SCHEMA, f'{{"score": {value}}}')
    assert outcome.success is False
    assert "parseable" in outcome.notes


_NAMES_SCHEMA = JSONSchemaSpec(
    schema={"type": "array", "items": {"type": "object", "required": ["name"]}}
)
_NAME_SCHEMA = JSONSchemaSpec(
    schema={
        "type": "object",
        "required": ["name"],
        "additionalProperties": False,
        "properties": {"name": {"type": "string"}},
    }
)


@pytest.mark.parametrize(
    ("spec", "response", "success"),
    (
        (_NAMES_SCHEMA, 'Here are the items: [{"name": "a"}]', True),
        (_NAMES_SCHEMA, '[{"name": "a"}]\nHope this helps!', True),
        (_NAME_SCHEMA, 'Result: [{"name": "x"}, 7]', False),
        (_NAME_SCHEMA, 'See [1]: {"name": "x"}', True),
    ),
)
def test_evaluate_json_schema_reads_the_outermost_value(spec, response, success):
    assert evaluate_json_schema(spec, response).success is success


def test_evaluate_json_schema_accepts_an_array_root():
    spec = JSONSchemaSpec(schema={"type": "array", "items": {"type": "integer"}})
    assert evaluate_json_schema(spec, "Here: [1, 2, 3].").success is True
    assert evaluate_json_schema(spec, '[1, "2"]').success is False


def test_validate_checks_keywords_only_against_their_own_type():
    schema = {
        "minLength": 3,
        "minimum": 5,
        "required": ["a"],
        "items": {"type": "null"},
    }
    assert validate(7, schema) == []
    assert validate("abcd", schema) == []
    assert validate({"a": 1}, schema) == []
    assert validate([None], schema) == []
    assert validate(4, schema) and validate("ab", schema)


def test_check_schema_accepts_an_integer_bound_too_large_for_a_float():
    schema = {"type": "number", "maximum": 10**309}
    check_schema(schema)
    assert validate(1e308, schema) == []
    with pytest.raises(JSONSchemaSubsetError, match="finite number"):
        check_schema({"minimum": float("nan")})


def test_check_schema_refuses_a_schema_too_deep_to_check():
    schema: dict = {}
    for _ in range(40):
        schema = {"items": schema}
    with pytest.raises(JSONSchemaSubsetError, match="deeper than 32 schemas"):
        check_schema(schema)


# --- Prose reasoning --------------------------------------------------------


def test_evaluate_prose_reasoning_passes_expected_answer():
    outcome = evaluate_prose_reasoning(
        PROSE_REASONING_TRAIN_PROBLEM.spec,
        "3 hours, since they close the gap at 70 mph.",
    )
    assert outcome.success is True
    assert outcome.quality_score == 1.0


def test_evaluate_prose_reasoning_fails_wrong_answer():
    outcome = evaluate_prose_reasoning(PROSE_REASONING_TRAIN_PROBLEM.spec, "5 hours.")
    assert outcome.success is False
    assert outcome.quality_score == 0.0
    assert outcome.notes


@pytest.mark.parametrize("response", ("3.5 hours.", "-3 hours.", "3e2 hours."))
def test_evaluate_prose_reasoning_rejects_numeric_prefix_match(response: str):
    outcome = evaluate_prose_reasoning(
        PROSE_REASONING_TRAIN_PROBLEM.spec,
        response,
    )
    assert outcome.success is False


# --- Dispatch ---------------------------------------------------------------


def test_evaluate_workload_dispatches_by_category():
    outcome = evaluate_workload(
        PROSE_REASONING_TRAIN_PROBLEM, "3 hours until they meet."
    )
    assert outcome.quality_metric == "exact_answer_pattern_match"


# --- Tool calls --------------------------------------------------------------

_REFUND_SPEC = ToolCallSpec(
    tools=(
        {
            "name": "refund_order",
            "parameters": {
                "type": "object",
                "required": ["order_id"],
                "properties": {
                    "order_id": {"type": "string"},
                    "full": {"type": "boolean"},
                },
            },
        },
        {"name": "lookup_order", "parameters": {"type": "object"}},
    ),
    expected_tool="refund_order",
    expected_arguments={"order_id": "A-17", "full": True},
)


def _call(name: str, arguments: str) -> ToolCall:
    return ToolCall(name=name, arguments=arguments)


@pytest.mark.parametrize(
    ("calls", "success", "note"),
    [
        ([_call("refund_order", '{"full": true, "order_id": "A-17"}')], True, None),
        (
            [
                _call("refund_order", '{"order_id": "A-17", "full": true}'),
                _call("lookup_order", "{}"),
            ],
            True,
            "1 further call(s) were not graded",
        ),
        ([], False, "without calling a tool"),
        ([_call("lookup_order", "{}")], False, "called 'lookup_order'"),
        (
            [
                _call("lookup_order", "{}"),
                _call("refund_order", '{"order_id": "A-17", "full": true}'),
            ],
            False,
            "called 'lookup_order'",
        ),
        ([_call("refund_order", '{"order_id": "A-17"')], False, "not valid JSON"),
        ([_call("refund_order", '["A-17"]')], False, "not a JSON object"),
        (
            [_call("refund_order", '{"order_id": "A-17", "full": NaN}')],
            False,
            "not valid JSON",
        ),
        ([_call("refund_order", '{"full": true}')], False, "'order_id' is missing"),
        (
            [_call("refund_order", '{"order_id": "A-18", "full": true}')],
            False,
            "'order_id' does not have the expected value",
        ),
        (
            [_call("refund_order", '{"order_id": "A-17", "full": 1}')],
            False,
            "'full' does not have the expected value",
        ),
        ([_call("refund_order", '{"order_id": 17, "full": true}')], False, "string"),
    ],
)
def test_tool_call_grading(calls, success, note):
    outcome = evaluate_workload(
        Workload(
            workload_id="refund-call",
            version="1",
            category=WorkloadCategory.TOOL_CALL,
            title="Refund",
            base_prompt="Refund A-17.\n",
            spec=_REFUND_SPEC,
        ),
        "",
        tool_calls=calls,
    )
    assert outcome.success is success
    assert outcome.quality_score == (1.0 if success else 0.0)
    assert outcome.quality_metric == "tool_call_match"
    if note is None:
        assert outcome.notes is None
    else:
        assert note in (outcome.notes or "")


def test_tool_call_without_arguments_reads_as_an_empty_object():
    spec = ToolCallSpec(
        tools=({"name": "ping", "parameters": {"type": "object"}},),
        expected_tool="ping",
        expected_arguments={},
    )
    assert evaluate_tool_call(spec, [_call("ping", "")]).success is True
    assert evaluate_tool_call(spec, [_call("ping", "  ")]).success is True


def test_text_workloads_ignore_tool_calls():
    outcome = evaluate_workload(
        STRUCTURED_JSON_PROFILE_EXTRACTION,
        '{"name": "Priya", "age": 34, "is_active": true}',
        tool_calls=[_call("anything", "{}")],
    )
    assert outcome.success is True
