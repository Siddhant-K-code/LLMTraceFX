"""A small, strict subset of JSON Schema for grading workload answers.

Supported assertions: ``type`` (one name or a list), ``enum``, ``required``,
``properties``, ``additionalProperties`` (``true`` or ``false`` only),
``items`` (one schema), ``minLength``/``maxLength`` and
``minimum``/``maximum``. The annotations ``$schema``, ``$comment``,
``title``, ``description``, ``examples`` and ``default`` are accepted and
ignored, as JSON Schema itself ignores them when validating.

Any other keyword (``$ref``, ``pattern``, ``oneOf``, ``format``, ...) is
refused by ``check_schema``. A validator that skipped an unknown keyword
would pass answers the author meant to fail, so a schema this module cannot
fully check is never accepted.

Each assertion applies only to instances of its type, as in JSON Schema:
``minLength`` ignores a number and ``minimum`` ignores a string. ``integer``
accepts a float with no fractional part, and ``true``/``false`` are never
numbers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

TYPE_NAMES = frozenset(
    {"null", "boolean", "integer", "number", "string", "array", "object"}
)
ASSERTION_KEYWORDS = frozenset(
    {
        "type",
        "enum",
        "required",
        "properties",
        "additionalProperties",
        "items",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
    }
)
ANNOTATION_KEYWORDS = frozenset(
    {"$schema", "$comment", "title", "description", "examples", "default"}
)
SUPPORTED_KEYWORDS = ASSERTION_KEYWORDS | ANNOTATION_KEYWORDS

#: Deeper schemas are refused, so checking and validating never recurse far.
MAX_SCHEMA_DEPTH = 32
# Bounds every JSON value in a schema, including enum, examples and default,
# so copying and comparing a schema cannot exhaust the Python stack.
MAX_JSON_NESTING = 100

#: Validation stops collecting after this many problems.
MAX_REPORTED_ERRORS = 20


class JSONSchemaSubsetError(ValueError):
    """Raised when a schema uses a keyword or value outside the subset."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _nesting_exceeds(value: Any, limit: int) -> bool:
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (dict, list)):
            if depth > limit:
                return True
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)
    return False


def check_schema(schema: Any, *, path: str = "$", depth: int = 0) -> None:
    """Raise ``JSONSchemaSubsetError`` unless ``schema`` is fully supported."""
    if depth == 0 and _nesting_exceeds(schema, MAX_JSON_NESTING):
        raise JSONSchemaSubsetError(
            f"{path} nests JSON objects and arrays deeper than {MAX_JSON_NESTING} "
            "levels"
        )
    if depth > MAX_SCHEMA_DEPTH:
        raise JSONSchemaSubsetError(
            f"{path} nests deeper than {MAX_SCHEMA_DEPTH} schemas"
        )
    if not isinstance(schema, dict):
        raise JSONSchemaSubsetError(
            f"{path} must be a schema object; boolean schemas are not supported"
        )
    unknown = sorted(set(schema) - SUPPORTED_KEYWORDS)
    if unknown:
        raise JSONSchemaSubsetError(
            f"{path} uses {unknown}, outside the supported subset "
            f"{sorted(ASSERTION_KEYWORDS)}; an unchecked keyword would let "
            "answers pass that the schema means to fail"
        )

    if "type" in schema:
        names = schema["type"]
        names_list = names if isinstance(names, list) else [names]
        if (
            not names_list
            or not all(isinstance(name, str) for name in names_list)
            or not set(names_list) <= TYPE_NAMES
            or len(set(names_list)) != len(names_list)
        ):
            raise JSONSchemaSubsetError(
                f"{path}.type must be one of {sorted(TYPE_NAMES)} or a "
                "non-empty list of distinct names from it"
            )
    if "enum" in schema and (
        not isinstance(schema["enum"], list) or not schema["enum"]
    ):
        raise JSONSchemaSubsetError(f"{path}.enum must be a non-empty list")
    if "required" in schema:
        required = schema["required"]
        if (
            not isinstance(required, list)
            or not all(isinstance(name, str) for name in required)
            or len(set(required)) != len(required)
        ):
            raise JSONSchemaSubsetError(
                f"{path}.required must be a list of distinct strings"
            )
    if "properties" in schema:
        properties = schema["properties"]
        if not isinstance(properties, dict):
            raise JSONSchemaSubsetError(f"{path}.properties must be an object")
        for name, subschema in properties.items():
            check_schema(
                subschema, path=f"{path}.properties[{name!r}]", depth=depth + 1
            )
    if "additionalProperties" in schema and not isinstance(
        schema["additionalProperties"], bool
    ):
        raise JSONSchemaSubsetError(
            f"{path}.additionalProperties must be true or false; a schema "
            "there is not supported"
        )
    if "items" in schema:
        if not isinstance(schema["items"], dict):
            raise JSONSchemaSubsetError(
                f"{path}.items must be one schema object; per-position item "
                "lists are not supported"
            )
        check_schema(schema["items"], path=f"{path}.items", depth=depth + 1)
    for key in ("minLength", "maxLength"):
        if key in schema and not _non_negative_int(schema[key]):
            raise JSONSchemaSubsetError(f"{path}.{key} must be a non-negative integer")
    for key in ("minimum", "maximum"):
        # Only floats can be non-finite; math.isfinite would overflow on an
        # integer too large for a float, which JSON allows.
        if key in schema and not (
            _is_number(schema[key])
            and not (isinstance(schema[key], float) and not math.isfinite(schema[key]))
        ):
            raise JSONSchemaSubsetError(f"{path}.{key} must be a finite number")
    if schema.get("minLength", 0) > schema.get("maxLength", math.inf):
        raise JSONSchemaSubsetError(
            f"{path}.minLength is greater than maxLength, so no string matches"
        )
    if schema.get("minimum", -math.inf) > schema.get("maximum", math.inf):
        raise JSONSchemaSubsetError(
            f"{path}.minimum is greater than maximum, so no number matches"
        )


def _type_matches(value: Any, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or (
            isinstance(value, float) and value.is_integer()
        )
    if name == "number":
        return _is_number(value)
    if name == "string":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list)
    return isinstance(value, dict)


def _json_equal(left: Any, right: Any) -> bool:
    """JSON equality: ``1 == 1.0``, but ``true`` is never ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if _is_number(left) and _is_number(right):
        return bool(left == right)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and bool(left == right)


def _describe(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if _is_number(value):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _validate(
    instance: Any, schema: Mapping[str, Any], path: str, errors: list[str]
) -> None:
    if len(errors) >= MAX_REPORTED_ERRORS:
        return
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_matches(instance, name) for name in names):
            errors.append(
                f"{path} is {_describe(instance)}, expected {' or '.join(names)}"
            )
            return
    if "enum" in schema and not any(
        _json_equal(instance, option) for option in schema["enum"]
    ):
        errors.append(f"{path} is not one of the enum values")
    if isinstance(instance, str):
        if len(instance) < schema.get("minLength", 0):
            errors.append(f"{path} is shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path} is longer than maxLength {schema['maxLength']}")
    elif _is_number(instance):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path} is below minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path} is above maximum {schema['maximum']}")
    elif isinstance(instance, dict):
        for name in schema.get("required", ()):
            if name not in instance:
                errors.append(f"{path} is missing required property {name!r}")
        properties = schema.get("properties", {})
        for name, subschema in properties.items():
            if name in instance:
                _validate(instance[name], subschema, f"{path}[{name!r}]", errors)
        if schema.get("additionalProperties") is False:
            extra = sorted(name for name in instance if name not in properties)
            if extra:
                errors.append(f"{path} has properties not in the schema: {extra}")
    elif isinstance(instance, list) and "items" in schema:
        for index, item in enumerate(instance):
            _validate(item, schema["items"], f"{path}[{index}]", errors)


def validate(instance: Any, schema: Mapping[str, Any]) -> list[str]:
    """Return the problems with ``instance``; an empty list means it is valid.

    ``schema`` must already have passed ``check_schema``. At most
    ``MAX_REPORTED_ERRORS`` problems are returned.
    """
    errors: list[str] = []
    _validate(instance, schema, "$", errors)
    return errors[:MAX_REPORTED_ERRORS]
