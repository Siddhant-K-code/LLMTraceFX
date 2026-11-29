"""User-authored workload packs.

A workload pack is a JSON file of workloads written by the user, in the same
shape as the built-in catalog. It lets a matrix run on prompts that look like
real traffic instead of only the three pinned catalog workloads.

Three rules keep a pack as trustworthy as the catalog:

* A pack is data and stays data. ``code_completion`` workloads are refused,
  because grading one runs the pack's ``test_code`` as a program. A pack, or a
  matrix manifest that embeds one, must never be a way to run code. Packs use
  the five graders that only read the answer: JSON field checks, an answer
  regex, a needle planted at a depth in the context filler, a JSON Schema
  subset, and a function call checked against the tools the pack offers.
* Validation is strict. Unknown keys, unknown JSON type names, regexes that do
  not compile, schema keywords outside the supported subset, needle values the
  answer could find without the needle, duplicate ids, and ids that collide
  with the built-in catalog are all errors, so a typo cannot quietly turn into
  a check that passes everything.
* A pack workload's effective version is its declared version plus a digest of
  its content, for example ``1+3f1c0a9b2d4e``. Editing a prompt or an
  evaluator without bumping the version still changes the version, so a
  resumed run cannot reuse results graded by the old definition, and
  ``compare`` never pairs runs made with different definitions.

``generate-matrix --workload-pack`` embeds the whole pack, with its SHA-256,
in the matrix manifest. ``workloads run`` and ``workloads run-api`` resolve
workloads from that embedded copy, so the manifest stays self-contained and
the pack file is not needed again.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .._artifact_io import (
    ArtifactReadError,
    read_bounded_regular_text,
    reject_non_finite_json_constant,
)
from .catalog import WORKLOADS, workload_by_id
from .json_schema_subset import (
    MAX_JSON_NESTING,
    JSONSchemaSubsetError,
    _nesting_exceeds,
    check_schema,
)
from .json_schema_subset import validate as validate_json_schema
from .materialize import longest_filler_text
from .schema import (
    JSONSchemaSpec,
    NeedleAtDepthSpec,
    ProseReasoningSpec,
    StructuredJSONSpec,
    ToolCallSpec,
    Workload,
    WorkloadCategory,
    WorkloadSpec,
)

WORKLOAD_PACK_SCHEMA_VERSION = "1"

#: Upper bound on a pack file. Generous for long user prompts, small enough
#: that a wrong path (a model file, say) fails fast instead of being read.
MAX_WORKLOAD_PACK_BYTES = 8 * 1024 * 1024

#: Lowercase so two ids cannot map to one prompt file on a case-insensitive
#: filesystem. 96 characters leaves room for the longest run id suffix
#: (``-16k-native-mtp-depth4``) inside the 128-character run id limit.
_WORKLOAD_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,95}$")
_PACK_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

_JSON_TYPE_NAMES = frozenset({"str", "int", "float", "bool", "list", "dict"})

_PACK_KEYS = frozenset(
    {"schema_version", "pack_id", "pack_version", "description", "workloads"}
)
_WORKLOAD_REQUIRED_KEYS = frozenset(
    {"workload_id", "version", "category", "title", "base_prompt", "spec"}
)
_WORKLOAD_OPTIONAL_KEYS = frozenset({"schema_version", "continuation_stub"})
_SPEC_KEYS: dict[WorkloadCategory, frozenset[str]] = {
    WorkloadCategory.STRUCTURED_JSON: frozenset({"required_fields", "field_types"}),
    WorkloadCategory.PROSE_REASONING: frozenset({"expected_answer_pattern"}),
    WorkloadCategory.NEEDLE_AT_DEPTH: frozenset({"needle", "needle_value", "depth"}),
    WorkloadCategory.JSON_SCHEMA: frozenset({"schema"}),
    WorkloadCategory.TOOL_CALL: frozenset(
        {"tools", "expected_tool", "expected_arguments"}
    ),
}

#: OpenAI's documented function-name rule, which the collector also applies.
_TOOL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TOOL_KEYS = frozenset({"name", "description", "parameters"})
_MAX_PACK_TOOLS = 32

_CODE_COMPLETION_REFUSAL = (
    "code_completion workloads are not accepted in a pack: grading one runs "
    "the pack's test_code as a program, and a pack or a manifest that embeds "
    "one must never be a way to run code. Use structured_json or "
    "prose_reasoning"
)


class WorkloadPackError(ValueError):
    """Raised when a workload pack is unreadable or invalid."""


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _declared_payload(workload: Workload) -> dict[str, Any]:
    payload = workload.to_dict()
    payload.pop("schema_version")
    return payload


def _effective_workload(declared: Workload) -> Workload:
    digest = _canonical_sha256(_declared_payload(declared))[:12]
    return Workload(
        workload_id=declared.workload_id,
        version=f"{declared.version}+{digest}",
        category=declared.category,
        title=declared.title,
        base_prompt=declared.base_prompt,
        spec=declared.spec,
        continuation_stub=declared.continuation_stub,
    )


def _require_string(
    data: Mapping[str, Any], key: str, *, context: str, allow_empty: bool = False
) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise WorkloadPackError(f"{context}.{key} must be a string")
    if not allow_empty and not value.strip():
        raise WorkloadPackError(f"{context}.{key} must be non-empty")
    return value


def _reject_unrepresentable_values(data: Any) -> None:
    """Refuse strings that cannot be hashed as UTF-8 and non-finite numbers.

    ``json.loads`` turns an escaped lone surrogate such as ``"\\ud800"`` into a
    ``str`` that UTF-8 cannot encode, so the content digest would fail later.
    It also turns a literal such as ``1e400`` into infinity, which the
    manifest that embeds the pack could not be read back with.
    """
    stack = [data]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            stack.extend(value)
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
        elif isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                raise WorkloadPackError(
                    "workload pack has a string with an unpaired surrogate escape "
                    "(\\ud800 to \\udfff), which is not valid Unicode text"
                ) from None
        elif isinstance(value, float) and not math.isfinite(value):
            raise WorkloadPackError(
                "workload pack has a number too large to represent as a finite "
                "JSON number"
            )


def _reject_unknown_keys(
    data: Mapping[str, Any], allowed: frozenset[str], *, context: str
) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise WorkloadPackError(
            f"{context} has unknown key(s) {unknown}; allowed keys are "
            f"{sorted(allowed)}"
        )


def _structured_json_spec(data: Mapping[str, Any], *, context: str) -> WorkloadSpec:
    required = data.get("required_fields")
    if (
        not isinstance(required, list)
        or not required
        or not all(isinstance(name, str) and name for name in required)
    ):
        raise WorkloadPackError(
            f"{context}.required_fields must be a non-empty list of non-empty "
            "strings"
        )
    if len(set(required)) != len(required):
        raise WorkloadPackError(f"{context}.required_fields has duplicates")
    field_types = data.get("field_types")
    if not isinstance(field_types, dict):
        raise WorkloadPackError(f"{context}.field_types must be an object")
    for name, type_name in field_types.items():
        if name not in required:
            raise WorkloadPackError(
                f"{context}.field_types names {name!r}, which is not in "
                "required_fields, so it would never be checked"
            )
        if not isinstance(type_name, str) or type_name not in _JSON_TYPE_NAMES:
            raise WorkloadPackError(
                f"{context}.field_types[{name!r}] is {type_name!r}; use one of "
                f"{sorted(_JSON_TYPE_NAMES)}"
            )
    return StructuredJSONSpec(
        required_fields=tuple(required), field_types=dict(field_types)
    )


def _prose_reasoning_spec(data: Mapping[str, Any], *, context: str) -> WorkloadSpec:
    pattern = _require_string(data, "expected_answer_pattern", context=context)
    try:
        re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise WorkloadPackError(
            f"{context}.expected_answer_pattern is not a valid regex: {exc}"
        ) from exc
    return ProseReasoningSpec(expected_answer_pattern=pattern)


def _needle_at_depth_spec(
    data: Mapping[str, Any], *, context: str, base_prompt: str
) -> WorkloadSpec:
    needle = _require_string(data, "needle", context=context)
    value = _require_string(data, "needle_value", context=context)
    if value not in needle:
        raise WorkloadPackError(
            f"{context}.needle_value {value!r} does not appear in needle, so no "
            "answer could find it there"
        )
    folded = value.casefold()
    for source, text in (
        ("base_prompt", base_prompt),
        ("the context filler", longest_filler_text()),
    ):
        if folded in text.casefold():
            raise WorkloadPackError(
                f"{context}.needle_value {value!r} already appears in {source}, "
                "so an answer could repeat it without finding the needle"
            )
    depth = data.get("depth")
    if (
        isinstance(depth, bool)
        or not isinstance(depth, (int, float))
        or not 0 <= depth <= 1
    ):
        raise WorkloadPackError(
            f"{context}.depth must be a number from 0 (start of the filler) to "
            "1 (end of the filler, just before the question)"
        )
    return NeedleAtDepthSpec(needle=needle, needle_value=value, depth=float(depth))


def _json_schema_spec(data: Mapping[str, Any], *, context: str) -> WorkloadSpec:
    schema = data.get("schema")
    try:
        check_schema(schema)
    except JSONSchemaSubsetError as exc:
        raise WorkloadPackError(f"{context}.schema: {exc}") from None
    assert isinstance(schema, dict)
    return JSONSchemaSpec(schema=schema)


def _tool_call_spec(data: Mapping[str, Any], *, context: str) -> WorkloadSpec:
    tools = data.get("tools")
    if not isinstance(tools, list) or not 1 <= len(tools) <= _MAX_PACK_TOOLS:
        raise WorkloadPackError(
            f"{context}.tools must be a list of 1 to {_MAX_PACK_TOOLS} tool objects"
        )
    names: list[str] = []
    for index, tool in enumerate(tools):
        where = f"{context}.tools[{index}]"
        if not isinstance(tool, dict):
            raise WorkloadPackError(f"{where} must be an object")
        _reject_unknown_keys(tool, _TOOL_KEYS, context=where)
        name = tool.get("name")
        if not isinstance(name, str) or not _TOOL_NAME_PATTERN.fullmatch(name):
            raise WorkloadPackError(
                f"{where}.name must match {_TOOL_NAME_PATTERN.pattern}"
            )
        if name in names:
            raise WorkloadPackError(f"{where}.name {name!r} is already defined")
        names.append(name)
        if "description" in tool:
            _require_string(tool, "description", context=where)
        parameters = tool.get("parameters")
        try:
            check_schema(parameters, path=f"{where}.parameters")
        except JSONSchemaSubsetError as exc:
            raise WorkloadPackError(str(exc)) from None
        assert isinstance(parameters, dict)
        if parameters.get("type") != "object":
            raise WorkloadPackError(
                f'{where}.parameters must declare "type": "object"; function '
                "arguments are always a JSON object"
            )
    expected_tool = data.get("expected_tool")
    if expected_tool not in names:
        raise WorkloadPackError(
            f"{context}.expected_tool must name one of the tools {names}"
        )
    expected_arguments = data.get("expected_arguments", {})
    if not isinstance(expected_arguments, dict):
        raise WorkloadPackError(f"{context}.expected_arguments must be an object")
    if _nesting_exceeds(expected_arguments, MAX_JSON_NESTING):
        raise WorkloadPackError(
            f"{context}.expected_arguments nests deeper than {MAX_JSON_NESTING} levels"
        )
    parameters = next(t for t in tools if t["name"] == expected_tool)["parameters"]
    properties = parameters.get("properties", {})
    for key, value in expected_arguments.items():
        if key not in properties:
            raise WorkloadPackError(
                f"{context}.expected_arguments[{key!r}] is not a property of "
                f"{expected_tool!r}, so no valid call could carry it"
            )
        problems = validate_json_schema(value, properties[key])
        if problems:
            raise WorkloadPackError(
                f"{context}.expected_arguments[{key!r}] does not satisfy its own "
                f"property schema, so no valid call could match it: "
                + "; ".join(problems)
            )
    return ToolCallSpec(
        tools=tuple(tools),
        expected_tool=expected_tool,
        expected_arguments=dict(expected_arguments),
    )


def _declared_workload(data: Any, *, index: int) -> Workload:
    context = f"workloads[{index}]"
    if not isinstance(data, dict):
        raise WorkloadPackError(f"{context} must be an object")
    _reject_unknown_keys(
        data, _WORKLOAD_REQUIRED_KEYS | _WORKLOAD_OPTIONAL_KEYS, context=context
    )
    missing = sorted(_WORKLOAD_REQUIRED_KEYS - set(data))
    if missing:
        raise WorkloadPackError(f"{context} is missing required key(s) {missing}")
    schema_version = data.get("schema_version", WORKLOAD_PACK_SCHEMA_VERSION)
    if schema_version != WORKLOAD_PACK_SCHEMA_VERSION:
        raise WorkloadPackError(
            f"{context}.schema_version must be {WORKLOAD_PACK_SCHEMA_VERSION!r}"
        )

    workload_id = _require_string(data, "workload_id", context=context)
    if not _WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise WorkloadPackError(
            f"{context}.workload_id {workload_id!r} must match "
            f"{_WORKLOAD_ID_PATTERN.pattern}"
        )
    context = f"workload {workload_id!r}"
    version = _require_string(data, "version", context=context)
    if "+" in version:
        raise WorkloadPackError(
            f"{context}.version must not contain '+'; the content digest is "
            "appended after it"
        )
    category_text = _require_string(data, "category", context=context)
    try:
        category = WorkloadCategory(category_text)
    except ValueError:
        raise WorkloadPackError(
            f"{context}.category {category_text!r} is not one of "
            f"{sorted(item.value for item in _SPEC_KEYS)}"
        ) from None
    if category is WorkloadCategory.CODE_COMPLETION:
        raise WorkloadPackError(f"{context}: {_CODE_COMPLETION_REFUSAL}")

    spec_data = data["spec"]
    spec_context = f"{context}.spec"
    if not isinstance(spec_data, dict):
        raise WorkloadPackError(f"{spec_context} must be an object")
    _reject_unknown_keys(spec_data, _SPEC_KEYS[category], context=spec_context)
    base_prompt = _require_string(data, "base_prompt", context=context)
    spec: WorkloadSpec
    if category is WorkloadCategory.STRUCTURED_JSON:
        spec = _structured_json_spec(spec_data, context=spec_context)
    elif category is WorkloadCategory.NEEDLE_AT_DEPTH:
        spec = _needle_at_depth_spec(
            spec_data, context=spec_context, base_prompt=base_prompt
        )
    elif category is WorkloadCategory.JSON_SCHEMA:
        spec = _json_schema_spec(spec_data, context=spec_context)
    elif category is WorkloadCategory.TOOL_CALL:
        spec = _tool_call_spec(spec_data, context=spec_context)
    else:
        spec = _prose_reasoning_spec(spec_data, context=spec_context)

    continuation_stub = data.get("continuation_stub", "")
    if not isinstance(continuation_stub, str):
        raise WorkloadPackError(f"{context}.continuation_stub must be a string")
    try:
        return Workload(
            workload_id=workload_id,
            version=version,
            category=category,
            title=_require_string(data, "title", context=context),
            base_prompt=base_prompt,
            spec=spec,
            continuation_stub=continuation_stub,
        )
    except ValueError as exc:
        raise WorkloadPackError(f"{context} is invalid: {exc}") from exc


@dataclass(frozen=True)
class WorkloadPack:
    """A validated, content-addressed set of user-authored workloads."""

    pack_id: str
    pack_version: str
    description: str
    declared_workloads: tuple[Workload, ...]
    """The workloads exactly as authored. Use ``workloads`` to run them."""
    workloads: tuple[Workload, ...] = field(init=False, repr=False, compare=False)
    """The workloads with content-bound effective versions."""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "workloads",
            tuple(_effective_workload(item) for item in self.declared_workloads),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": WORKLOAD_PACK_SCHEMA_VERSION,
            "pack_id": self.pack_id,
            "pack_version": self.pack_version,
            "description": self.description,
            "workloads": [_declared_payload(item) for item in self.declared_workloads],
        }

    @property
    def sha256(self) -> str:
        """SHA-256 of the canonical JSON form, independent of file formatting."""
        return _canonical_sha256(self.to_dict())

    def workload(self, workload_id: str) -> Workload | None:
        for item in self.workloads:
            if item.workload_id == workload_id:
                return item
        return None

    @classmethod
    def from_dict(cls, data: Any) -> WorkloadPack:
        if not isinstance(data, dict):
            raise WorkloadPackError("a workload pack must be a JSON object")
        _reject_unrepresentable_values(data)
        _reject_unknown_keys(data, _PACK_KEYS, context="pack")
        if data.get("schema_version") != WORKLOAD_PACK_SCHEMA_VERSION:
            raise WorkloadPackError(
                f"pack.schema_version must be {WORKLOAD_PACK_SCHEMA_VERSION!r}"
            )
        pack_id = _require_string(data, "pack_id", context="pack")
        if not _PACK_ID_PATTERN.fullmatch(pack_id):
            raise WorkloadPackError(
                f"pack.pack_id {pack_id!r} must match {_PACK_ID_PATTERN.pattern}"
            )
        pack_version = _require_string(data, "pack_version", context="pack")
        description = (
            _require_string(data, "description", context="pack", allow_empty=True)
            if "description" in data
            else ""
        )
        raw_workloads = data.get("workloads")
        if not isinstance(raw_workloads, list) or not raw_workloads:
            raise WorkloadPackError("pack.workloads must be a non-empty list")

        builtin_ids = {item.workload_id for item in WORKLOADS}
        seen: set[str] = set()
        declared: list[Workload] = []
        for index, item in enumerate(raw_workloads):
            workload = _declared_workload(item, index=index)
            if workload.workload_id in builtin_ids:
                raise WorkloadPackError(
                    f"workload_id {workload.workload_id!r} is a built-in catalog "
                    "workload; choose a different id"
                )
            if workload.workload_id in seen:
                raise WorkloadPackError(
                    f"workload_id {workload.workload_id!r} appears more than once"
                )
            seen.add(workload.workload_id)
            declared.append(workload)
        return cls(
            pack_id=pack_id,
            pack_version=pack_version,
            description=description,
            declared_workloads=tuple(declared),
        )

    @classmethod
    def from_json(cls, payload: str) -> WorkloadPack:
        try:
            data = json.loads(payload, parse_constant=reject_non_finite_json_constant)
        except (ValueError, RecursionError) as exc:
            raise WorkloadPackError(f"workload pack is not valid JSON: {exc}") from exc
        return cls.from_dict(data)


def load_workload_pack(path: str | Path) -> WorkloadPack:
    """Read and validate a workload pack file."""
    try:
        payload = read_bounded_regular_text(path, MAX_WORKLOAD_PACK_BYTES)
    except (OSError, ArtifactReadError) as exc:
        raise WorkloadPackError(f"cannot read workload pack {path}: {exc}") from exc
    return WorkloadPack.from_json(payload)


def resolve_workload(workload_id: str, pack: WorkloadPack | None = None) -> Workload:
    """Find a workload in ``pack`` first, then in the built-in catalog.

    Pack ids cannot collide with catalog ids, so the order only matters for
    speed. Raises ``KeyError`` when neither has the id.
    """
    if pack is not None:
        found = pack.workload(workload_id)
        if found is not None:
            return found
    return workload_by_id(workload_id)


def workload_source(pack: WorkloadPack | None) -> str:
    """Name the place a workload id was looked up, for error messages."""
    if pack is None:
        return "catalog"
    return f"catalog or workload pack {pack.pack_id!r}"


def workload_origin(workload_id: str, pack: WorkloadPack | None) -> str:
    """Name the place a resolved workload came from, for error messages."""
    if pack is None or pack.workload(workload_id) is None:
        return "catalog"
    return f"workload pack {pack.pack_id!r}"
