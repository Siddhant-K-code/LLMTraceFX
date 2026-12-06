"""Synthetic K2-Vendor-Verifier output for the vendor verifier importer tests.

Not a test module (no ``test_`` prefix, so pytest never collects it). The
K2-Vendor-Verifier repository has no license, so nothing here is copied
from it: records follow the shape its ``tool_calls_eval.py`` writes, with
made-up requests and answers. ``hash`` is computed the way that script
computes it, so a record passes the importer's checks unless a test edits
it afterwards.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MODEL = "kimi-k2-0905"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def k2vv_hash(request: dict[str, Any]) -> str:
    text = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def record(
    index: int,
    finish: str | None = "stop",
    *,
    valid: bool | None = None,
    model: str = MODEL,
    question: str | None = None,
    usage: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """A record as tool_calls_eval.py writes it; ``finish=None`` is a failure."""
    request = {
        "messages": [
            {"role": "user", "content": question or f"Weather question {index}?"}
        ],
        "tools": TOOLS,
        "model": model,
        "temperature": 0.6,
        "max_tokens": 4096,
    }
    if finish is None:
        response: dict[str, Any] = {"error": "APIStatusError: 500"}
    else:
        message: dict[str, Any] = {"role": "assistant", "content": ""}
        if finish == "tool_calls":
            message["tool_calls"] = [
                {
                    "id": f"call_{index}",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Paris"}),
                    },
                }
            ]
        response = {
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": usage
            or {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }
    data = {
        "data_index": index,
        "request": request,
        "response": response,
        "status": "failed" if finish is None else "success",
        "finish_reason": finish,
        "tool_calls_valid": valid,
        "last_run_at": "2026-01-19T10:00:00",
        "duration_ms": 1200,
        "hash": k2vv_hash(request),
    }
    data.update(extra)
    return data


def write_results(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    return path


def summary_for(records: list[dict[str, Any]], *, run_keys: bool = True) -> dict:
    """What K2VV's compute_summary writes for ``records`` when a run finishes."""
    summary: dict[str, Any] = {
        "model": records[0]["request"]["model"],
        "success_count": 0,
        "failure_count": 0,
        "finish_stop": 0,
        "finish_tool_calls": 0,
        "finish_others": 0,
        "finish_others_detail": {},
        "schema_validation_error_count": 0,
        "successful_tool_call_count": 0,
    }
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for item in records:
        for key, value in (item["response"].get("usage") or {}).items():
            if key in usage and isinstance(value, int):
                usage[key] += value
        summary[
            "success_count" if item["status"] == "success" else "failure_count"
        ] += 1
        finish = item["finish_reason"]
        if finish == "stop":
            summary["finish_stop"] += 1
        elif finish == "tool_calls":
            summary["finish_tool_calls"] += 1
            key = (
                "successful_tool_call_count"
                if item["tool_calls_valid"]
                else "schema_validation_error_count"
            )
            summary[key] += 1
        elif finish:
            summary["finish_others"] += 1
            detail = summary["finish_others_detail"]
            detail[finish] = detail.get(finish, 0) + 1
    if run_keys:
        summary.update(
            usage=usage,
            eval_started_at="2026-01-19T10:00:00",
            eval_finished_at="2026-01-19T10:30:00",
            eval_duration_ms=1_800_000,
        )
    return summary


def write_summary(path: Path, summary: dict[str, Any]) -> Path:
    # tool_calls_eval.py indents summary.json by four spaces.
    path.write_text(json.dumps(summary, indent=4), encoding="utf-8")
    return path


def run_records() -> list[dict[str, Any]]:
    """Seven answers covering every count compute_summary keeps."""
    return [
        record(1, "stop"),
        record(2, "tool_calls", valid=True),
        record(3, "tool_calls", valid=False),
        record(4, "tool_calls", valid=None),
        record(5, "length"),
        record(6, None),
        record(8, "content_filter", extra_body={"thinking": {"type": "enabled"}}),
    ]
