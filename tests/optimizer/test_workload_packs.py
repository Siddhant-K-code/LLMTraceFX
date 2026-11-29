"""Tests for user-authored workload packs and their embedding in a matrix."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from llmtracefx.optimizer.workloads.catalog import STRUCTURED_JSON_PROFILE_EXTRACTION
from llmtracefx.optimizer.workloads.evaluators import evaluate_workload
from llmtracefx.optimizer.workloads.materialize import materialize_prompt
from llmtracefx.optimizer.workloads.matrix import (
    MatrixManifest,
    MatrixSchemaError,
    generate_matrix,
    write_matrix,
)
from llmtracefx.optimizer.workloads.packs import (
    WorkloadPack,
    WorkloadPackError,
    load_workload_pack,
)
from llmtracefx.optimizer.workloads.schema import ContextTier, WorkloadSchemaError

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "optimizer"
EXAMPLE_PACK = EXAMPLES / "workload-pack-support-triage.json"
GRADERS_EXAMPLE_PACK = EXAMPLES / "workload-pack-provider-audit.json"

NEEDLE_WORKLOAD: dict[str, Any] = {
    "workload_id": "vault-code",
    "version": "1",
    "category": "needle_at_depth",
    "title": "Vault code",
    "base_prompt": "What is the vault code? Reply with the code only.\n",
    "spec": {
        "needle": "The vault code is QX-7391-LM.",
        "needle_value": "QX-7391-LM",
        "depth": 0.5,
    },
}
SCHEMA_WORKLOAD: dict[str, Any] = {
    "workload_id": "order-json",
    "version": "1",
    "category": "json_schema",
    "title": "Order",
    "base_prompt": "Return the order as JSON.\n",
    "spec": {
        "schema": {
            "type": "object",
            "required": ["id", "qty"],
            "additionalProperties": False,
            "properties": {
                "id": {"type": "string", "minLength": 3},
                "qty": {"type": "integer", "minimum": 1},
            },
        }
    },
}


def pack_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": "1",
        "pack_id": "my-pack",
        "pack_version": "1",
        "workloads": [
            {
                "workload_id": "ticket-json",
                "version": "1",
                "category": "structured_json",
                "title": "Ticket fields",
                "base_prompt": "Return JSON with id (string).\n",
                "spec": {"required_fields": ["id"], "field_types": {"id": "str"}},
            },
            {
                "workload_id": "sla-answer",
                "version": "1",
                "category": "prose_reasoning",
                "title": "SLA",
                "base_prompt": "When is it due? Answer HH:MM first.\n",
                "spec": {"expected_answer_pattern": r"^\s*10:20\b"},
            },
        ],
    }
    data.update(overrides)
    return data


def with_workload(index: int, **changes: Any) -> dict[str, Any]:
    data = pack_dict()
    data["workloads"][index].update(changes)
    return data


def grader_pack_dict() -> dict[str, Any]:
    return pack_dict(
        workloads=[copy.deepcopy(NEEDLE_WORKLOAD), copy.deepcopy(SCHEMA_WORKLOAD)]
    )


def with_grader_spec(index: int, **changes: Any) -> dict[str, Any]:
    data = grader_pack_dict()
    data["workloads"][index]["spec"].update(changes)
    return data


@pytest.mark.parametrize(
    ("path", "pack_id"),
    [(EXAMPLE_PACK, "support-triage"), (GRADERS_EXAMPLE_PACK, "provider-audit")],
)
def test_example_pack_loads_with_content_bound_versions(path, pack_id):
    pack = load_workload_pack(path)
    assert pack.pack_id == pack_id
    for declared, effective in zip(
        pack.declared_workloads, pack.workloads, strict=True
    ):
        prefix, digest = effective.version.split("+")
        assert prefix == declared.version
        assert len(digest) == 12


def test_pack_sha256_ignores_file_formatting():
    data = pack_dict()
    compact = WorkloadPack.from_json(json.dumps(data, separators=(",", ":")))
    pretty = WorkloadPack.from_json(json.dumps(data, indent=4, sort_keys=True))
    assert compact.sha256 == pretty.sha256


def test_editing_a_workload_without_a_version_bump_changes_its_version():
    before = WorkloadPack.from_dict(pack_dict())
    edited = pack_dict()
    edited["workloads"][1]["spec"]["expected_answer_pattern"] = r"^\s*11:20\b"
    after = WorkloadPack.from_dict(edited)

    assert before.workloads[1].version != after.workloads[1].version
    assert before.workloads[0].version == after.workloads[0].version
    assert before.sha256 != after.sha256


def test_needle_and_schema_workloads_round_trip_and_grade():
    pack = WorkloadPack.from_dict(grader_pack_dict())
    needle, schema = pack.workloads

    assert WorkloadPack.from_dict(pack.to_dict()) == pack
    prompt = materialize_prompt(needle, ContextTier.TIER_2K).text
    assert "The vault code is QX-7391-LM." in prompt
    assert evaluate_workload(needle, "It is qx-7391-lm.").success is True
    assert evaluate_workload(schema, '{"id": "A-1", "qty": 2}').success is True
    assert evaluate_workload(schema, '{"id": "A-1", "qty": 0}').success is False


def test_editing_a_schema_changes_the_workload_version():
    before = WorkloadPack.from_dict(grader_pack_dict())
    edited = grader_pack_dict()
    edited["workloads"][1]["spec"]["schema"]["properties"]["qty"]["minimum"] = 2
    after = WorkloadPack.from_dict(edited)

    assert before.workloads[1].version != after.workloads[1].version
    assert before.workloads[0].version == after.workloads[0].version


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (with_grader_spec(0, needle_value="QX-0000"), "does not appear in needle"),
        (
            with_grader_spec(0, needle="The code is vault.", needle_value="vault"),
            "already appears in base_prompt",
        ),
        (
            with_grader_spec(0, needle="Look in segment 0042.", needle_value="0042"),
            "already appears in the context filler",
        ),
        (with_grader_spec(0, depth=1.5), "depth must be a number"),
        (with_grader_spec(0, depth=True), "depth must be a number"),
        (with_grader_spec(0, depth="0.5"), "depth must be a number"),
        (with_grader_spec(0, seed=1), "unknown key"),
        (with_grader_spec(1, schema={"$ref": "#/a"}), "outside the supported"),
        (with_grader_spec(1, schema={"pattern": "^a"}), "outside the supported"),
        (with_grader_spec(1, schema=True), "boolean schemas are not supported"),
        (
            with_grader_spec(1, schema={"minLength": 5, "maxLength": 2}),
            "minLength is greater than maxLength",
        ),
        (
            with_grader_spec(1, schema={"properties": {"a": {"type": "str"}}}),
            r"properties\['a'\]\.type must be one of",
        ),
        (
            with_grader_spec(1, schema={"minimum": float("inf")}),
            "finite JSON number",
        ),
        (
            with_grader_spec(
                1, schema={"examples": [json.loads("[" * 120 + "]" * 120)]}
            ),
            "deeper than 100 levels",
        ),
    ],
)
def test_invalid_grader_specs_are_refused(data, message):
    with pytest.raises(WorkloadPackError, match=message):
        WorkloadPack.from_dict(data)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            with_workload(
                0,
                category="code_completion",
                spec={"test_code": "import os"},
            ),
            "must never be a way to run code",
        ),
        (with_workload(0, notes="x"), "unknown key"),
        (
            with_workload(
                0, spec={"required_fields": ["id"], "field_types": {}, "x": 1}
            ),
            "unknown key",
        ),
        (
            with_workload(1, spec={"expected_answer_pattern": "("}),
            "not a valid regex",
        ),
        (
            with_workload(
                0,
                spec={"required_fields": ["id"], "field_types": {"other": "str"}},
            ),
            "never be checked",
        ),
        (
            with_workload(
                0,
                spec={"required_fields": ["id"], "field_types": {"id": "string"}},
            ),
            "use one of",
        ),
        (
            with_workload(
                0,
                spec={"required_fields": ["id"], "field_types": {"id": []}},
            ),
            "use one of",
        ),
        (with_workload(0, title="\ud800"), "unpaired surrogate"),
        (
            with_workload(0, spec={"required_fields": [], "field_types": {}}),
            "non-empty list",
        ),
        (
            with_workload(
                0, workload_id=STRUCTURED_JSON_PROFILE_EXTRACTION.workload_id
            ),
            "built-in catalog",
        ),
        (with_workload(1, workload_id="ticket-json"), "more than once"),
        (with_workload(0, workload_id="Ticket"), "must match"),
        (with_workload(0, version="1+abc"), r"must not contain '\+'"),
        (pack_dict(workloads=[]), "non-empty list"),
        (pack_dict(schema_version="2"), "schema_version"),
        (pack_dict(extra=True), "unknown key"),
    ],
)
def test_invalid_packs_are_refused(data, message):
    with pytest.raises(WorkloadPackError, match=message):
        WorkloadPack.from_dict(data)


def test_load_refuses_a_number_that_overflows_to_infinity(tmp_path):
    path = tmp_path / "pack.json"
    path.write_text(
        json.dumps(grader_pack_dict()).replace('"minimum": 1', '"minimum": 1e400')
    )
    with pytest.raises(WorkloadPackError, match="finite JSON number"):
        load_workload_pack(path)


def test_load_refuses_a_non_finite_json_constant(tmp_path):
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack_dict()).replace('"1"', "NaN", 1))
    with pytest.raises(WorkloadPackError, match="not valid JSON"):
        load_workload_pack(path)


def write_pack_matrix(tmp_path: Path) -> tuple[WorkloadPack, Path]:
    pack = WorkloadPack.from_dict(pack_dict())
    output_dir = tmp_path / "matrix"
    write_matrix(
        generate_matrix(
            model_id="local/test-model",
            model_family="qwen3_next",
            output_dir=str(output_dir),
            workload_pack=pack,
            context_tiers=(ContextTier.TIER_2K,),
            mtp_depths=(2,),
        )
    )
    return pack, output_dir / "manifest.json"


def test_manifest_embeds_the_pack_and_pins_effective_versions(tmp_path):
    pack, path = write_pack_matrix(tmp_path)
    manifest = MatrixManifest.read_json(path)

    assert manifest.workload_pack == pack
    assert manifest.workload_pack is not None
    assert manifest.workload_pack.sha256 == pack.sha256
    pinned = {(e.workload_id, e.workload_version) for e in manifest.entries}
    assert pinned == {(w.workload_id, w.version) for w in pack.workloads}


def test_manifest_without_a_pack_has_no_pack_key(tmp_path):
    manifest = generate_matrix(
        model_id="m",
        model_family="qwen3_next",
        output_dir=str(tmp_path / "matrix"),
        workloads=(STRUCTURED_JSON_PROFILE_EXTRACTION,),
        context_tiers=(ContextTier.TIER_2K,),
    )
    assert "workload_pack" not in manifest.to_dict()


def test_generate_matrix_refuses_workloads_and_a_pack_together(tmp_path):
    with pytest.raises(ValueError, match="workload_pack"):
        generate_matrix(
            model_id="m",
            model_family="qwen3_next",
            output_dir=str(tmp_path / "matrix"),
            workloads=(STRUCTURED_JSON_PROFILE_EXTRACTION,),
            workload_pack=WorkloadPack.from_dict(pack_dict()),
        )


def test_an_edited_embedded_pack_is_refused(tmp_path):
    _, path = write_pack_matrix(tmp_path)
    data = json.loads(path.read_text())
    data["workload_pack"]["pack"]["workloads"][1]["spec"][
        "expected_answer_pattern"
    ] = "."
    with pytest.raises(MatrixSchemaError, match="does not match its recorded sha256"):
        MatrixManifest.from_dict(data)


def test_an_embedded_code_completion_workload_is_refused(tmp_path):
    """Validation runs before the hash check, so no recorded hash helps."""
    _, path = write_pack_matrix(tmp_path)
    data = json.loads(path.read_text())
    data["workload_pack"]["pack"]["workloads"][0].update(
        category="code_completion", spec={"test_code": "import os"}
    )
    with pytest.raises(MatrixSchemaError, match="must never be a way to run code"):
        MatrixManifest.from_dict(data)


# --- tool_call workloads -------------------------------------------------------

TOOL_WORKLOAD: dict[str, Any] = {
    "workload_id": "refund-call",
    "version": "1",
    "category": "tool_call",
    "title": "Refund call",
    "base_prompt": "Refund order A-17 in full. Use a tool.\n",
    "spec": {
        "tools": [
            {
                "name": "refund_order",
                "description": "Refund an order.",
                "parameters": {
                    "type": "object",
                    "required": ["order_id", "full"],
                    "properties": {
                        "order_id": {"type": "string"},
                        "full": {"type": "boolean"},
                    },
                },
            },
            {"name": "lookup_order", "parameters": {"type": "object"}},
        ],
        "expected_tool": "refund_order",
        "expected_arguments": {"order_id": "A-17", "full": True},
    },
}


def with_tool_spec(**changes: Any) -> dict[str, Any]:
    workload = copy.deepcopy(TOOL_WORKLOAD)
    workload["spec"].update(changes)
    return pack_dict(workloads=[workload])


def with_first_tool(**changes: Any) -> dict[str, Any]:
    data = with_tool_spec()
    data["workloads"][0]["spec"]["tools"][0].update(changes)
    return data


def test_tool_call_workload_round_trips_and_needs_recorded_calls():
    pack = WorkloadPack.from_dict(pack_dict(workloads=[copy.deepcopy(TOOL_WORKLOAD)]))
    (workload,) = pack.workloads

    assert WorkloadPack.from_dict(pack.to_dict()) == pack
    assert [t["function"]["name"] for t in workload.spec.openai_tools()] == [
        "refund_order",
        "lookup_order",
    ]
    with pytest.raises(WorkloadSchemaError, match="workloads run-api"):
        evaluate_workload(workload, "I refunded it.")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (with_tool_spec(tools=[]), "list of 1 to 32"),
        (with_tool_spec(tools={"name": "x"}), "list of 1 to 32"),
        (with_first_tool(name="refund order"), "name must match"),
        (with_first_tool(strict=True), "unknown key"),
        (with_first_tool(description=3), "description"),
        (with_first_tool(parameters=None), "must be a schema object"),
        (with_first_tool(parameters={"type": "string"}), '"type": "object"'),
        (with_first_tool(parameters={"$ref": "#/a"}), "outside the supported"),
        (with_first_tool(name="lookup_order"), "already defined"),
        (with_tool_spec(expected_tool="delete_order"), "must name one of"),
        (with_tool_spec(expected_arguments=["A-17"]), "must be an object"),
        (with_tool_spec(expected_arguments={"reason": "x"}), "not a property"),
        (with_tool_spec(expected_arguments={"full": "yes"}), "own property schema"),
        (
            with_tool_spec(
                expected_arguments={"order_id": json.loads("[" * 120 + "]" * 120)}
            ),
            "deeper than 100 levels",
        ),
        (with_tool_spec(tool_choice="required"), "unknown key"),
    ],
)
def test_invalid_tool_call_specs_are_refused(data, message):
    with pytest.raises(WorkloadPackError, match=message):
        WorkloadPack.from_dict(data)
