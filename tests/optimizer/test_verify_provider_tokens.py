"""``verify-provider report --tokenizer``: local prompt-token counts.

A fake ``tokenizers`` module counts one token per character, so a count
is the length of the rendered text. Templates render through the real
jinja2 sandbox, set up as transformers sets it up.
"""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_verify_provider import (
    TIERS,
    Bundle,
    by_label,
    config_dict,
    invoke,
    make_config,
    report,
    run,
)
from test_workloads_api_verify import (
    API_KEY,
    ENV_VAR,
    GOOD_JSON_ANSWER,
    REFUND_TOOL_PACK,
    FakeResponse,
    answer_stream,
    build_manifest,
    sse,
    tool_call_stream,
)

from llmtracefx.optimizer.collectors.openai_api import HTTPRequest
from llmtracefx.optimizer.replay import tokenizer as tok
from llmtracefx.optimizer.replay.tokenizer import TokenizerError
from llmtracefx.optimizer.verify_provider import tokens
from llmtracefx.optimizer.verify_provider.report import render_text
from llmtracefx.optimizer.verify_provider.tokens import (
    ChatTokenizer,
    load_chat_tokenizer,
)
from llmtracefx.optimizer.workloads.matrix import (
    MatrixManifest,
    generate_matrix,
    write_matrix,
)
from llmtracefx.optimizer.workloads.packs import WorkloadPack
from llmtracefx.optimizer.workloads.schema import ContextTier

COMMIT = "a" * 40

# Exercises what transformers adds to the sandbox: namespace, dict,
# loopcontrols, the generation tag, raise_exception, strftime_now and a
# tojson that neither escapes HTML nor sorts keys.
TEMPLATE = """{{ bos_token }}
{%- set ns = namespace(system=none) %}
{%- set tally = dict(turns=0) %}
{%- for message in messages %}
    {%- if message.role == 'system' %}
        {%- set ns.system = message.content %}
        {%- continue %}
    {%- endif %}
    {%- if message.role not in ['user', 'assistant'] %}
        {{- raise_exception('unknown role ' + message.role) }}
    {%- endif %}
<{{ message.role }}>{% generation %}{{ message.content }}{% endgeneration %}\
</{{ message.role }}>{{ eos_token }}
{% endfor %}
{%- if tools %}
<tools>{{ tools | tojson }}</tools>
{% endif %}
{%- if ns.system %}<system>{{ ns.system }}</system>
{% endif %}
{%- if add_generation_prompt %}<assistant>{{ strftime_now('%%') }}{% endif %}
"""
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "refund",
            "description": "Rembourser é",
            "parameters": {"type": "object", "properties": {"z": {}, "a": {}}},
        },
    }
]
SPECIAL = {"bos_token": {"content": "<s>", "lstrip": False}, "eos_token": "</s>"}


class CharTokenizer:
    def encode_batch(
        self, texts: list[str], add_special_tokens: bool = True
    ) -> list[Any]:
        assert add_special_tokens is False
        return [SimpleNamespace(ids=[ord(char) for char in text]) for text in texts]


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Fake ``tokenizers`` and ``huggingface_hub``; jinja2 stays real."""
    fake = SimpleNamespace(
        files={},
        downloads=[],
        error=None,
        tree=RemoteEntryNotFoundError("404 Client Error: Entry Not Found"),
        listed=[],
        cache={},
        cached=None,
    )

    def hf_hub_download(**kwargs: Any) -> str:
        fake.downloads.append((kwargs["filename"], kwargs["revision"]))
        if kwargs["filename"] not in fake.files:
            raise fake.error
        return str(fake.files[kwargs["filename"]])

    def list_repo_tree(**kwargs: Any) -> Iterator[Any]:
        fake.listed.append((kwargs["path_in_repo"], kwargs["revision"]))
        if isinstance(fake.tree, Exception):
            raise fake.tree
        return iter(SimpleNamespace(path=path) for path in fake.tree)

    def try_to_load_from_cache(repo_id: str, filename: str, revision: Any) -> Any:
        return fake.cache.get(filename, fake.cached)

    modules = {
        "tokenizers": SimpleNamespace(
            Tokenizer=SimpleNamespace(from_str=lambda text: CharTokenizer())
        ),
        "huggingface_hub": SimpleNamespace(
            hf_hub_download=hf_hub_download,
            HfApi=lambda: SimpleNamespace(list_repo_tree=list_repo_tree),
            try_to_load_from_cache=try_to_load_from_cache,
        ),
    }
    monkeypatch.setattr(
        tok,
        "_import",
        lambda name: (
            modules[name] if name in modules else importlib.import_module(name)
        ),
    )
    return fake


def tokenizer_dir(
    folder: Path, config: Mapping[str, Any] | None = None, **files: str
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tokenizer.json").write_text("{}")
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": TEMPLATE, **SPECIAL} if config is None else config)
    )
    for name, text in files.items():
        (folder / name.replace("__", ".")).write_text(text)
    return folder


def messages(system: str | None, prompt: str) -> list[dict[str, str]]:
    return tokens._messages(system, prompt)


def test_a_template_renders_as_transformers_renders_it(hub, tmp_path):
    chat = load_chat_tokenizer(str(tokenizer_dir(tmp_path / "private-folder")))

    text = chat.render(messages("Be brief.", "Hi <b>"), TOOLS)

    # Rendered by transformers 5.24's apply_chat_template with these inputs.
    assert text == (
        "<s><user>Hi <b></user></s>\n"
        '<tools>[{"type": "function", "function": {"name": "refund", '
        '"description": "Rembourser é", "parameters": {"type": "object", '
        '"properties": {"z": {}, "a": {}}}}}]</tools>\n'
        "<system>Be brief.</system>\n<assistant>%"
    )
    assert chat.count(messages("Be brief.", "Hi <b>"), TOOLS) == len(text)
    assert chat.render(messages(None, "Hi"), None) == (
        "<s><user>Hi</user></s>\n<assistant>%"
    )
    identity = chat.to_dict()
    assert identity["special_tokens"] == "only those the chat template writes"
    assert [item["file"] for item in identity["chat_template"]["files"]] == [
        "tokenizer_config.json"
    ]
    assert identity["chat_template"]["templates"] == ["default"]
    assert identity["name"] == "tokenizer.json"
    assert "private-folder" not in json.dumps(identity)


@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("{% set ns = namespace(_x=1) %}", "underscore name '_x'"),
        ("{% set ns = namespace(a=1) %}{% set ns._b = 2 %}", "underscore name '_b'"),
        ("{{ ''.__class__.__mro__[1].__subclasses__() }}", "is unsafe"),
        ("{{ raise_exception('no tools here') }}", "no tools here"),
    ],
)
def test_a_template_cannot_leave_the_sandbox(hub, tmp_path, source, error):
    chat = load_chat_tokenizer(
        str(tokenizer_dir(tmp_path / "tok", {"chat_template": source}))
    )

    with pytest.raises(Exception, match=error):
        chat.render(messages(None, "Hi"), None)


def test_the_template_and_special_tokens_come_from_where_transformers_reads_them(
    hub, tmp_path
):
    folder = tokenizer_dir(
        tmp_path / "tok",
        {"chat_template": "config", "bos_token": "<s>"},
        chat_template__jinja="{{ bos_token }}file",
        special_tokens_map__json=json.dumps({"bos_token": {"content": "<B>"}}),
    )
    chat = load_chat_tokenizer(str(folder))
    assert chat.render(messages(None, "Hi"), None) == "<B>file"
    assert list(chat.template.files) == ["chat_template.jinja"]

    # With added_tokens_decoder, transformers leaves special_tokens_map.json alone.
    config = {"chat_template": "x", "bos_token": "<s>", "added_tokens_decoder": {}}
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    assert load_chat_tokenizer(str(folder)).render([], None) == "<s>file"


def test_named_templates_use_tool_use_whenever_tools_are_sent(hub, tmp_path):
    named = [
        {"name": "default", "template": "plain"},
        {"name": "tool_use", "template": "{{ tools | length }} tools"},
    ]
    chat = load_chat_tokenizer(
        str(tokenizer_dir(tmp_path / "tok", {"chat_template": named}))
    )

    assert chat.render(messages(None, "Hi"), None) == "plain"
    assert chat.render(messages(None, "Hi"), TOOLS) == "1 tools"
    assert chat.to_dict()["chat_template"]["templates"] == ["default", "tool_use"]


def test_named_template_files_replace_the_templates_in_the_config(hub, tmp_path):
    folder = tokenizer_dir(
        tmp_path / "tok",
        {"chat_template": "config", **SPECIAL},
        chat_template__jinja="plain",
    )
    named = folder / "additional_chat_templates"
    named.mkdir()
    (named / "tool_use.jinja").write_text("{{ bos_token }}{{ tools | length }} tools")
    (named / "notes.txt").write_text("not a template")

    chat = load_chat_tokenizer(str(folder))

    assert chat.render(messages(None, "Hi"), None) == "plain"
    assert chat.render(messages(None, "Hi"), TOOLS) == "<s>1 tools"
    assert [item["file"] for item in chat.to_dict()["chat_template"]["files"]] == [
        "chat_template.jinja",
        "additional_chat_templates/tool_use.jinja",
    ]

    # Without chat_template.jinja there is no default, as in transformers:
    # tool rows still render, the others cannot.
    (folder / "chat_template.jinja").unlink()
    chat = load_chat_tokenizer(str(folder))
    assert chat.render(messages(None, "Hi"), TOOLS) == "<s>1 tools"
    with pytest.raises(TokenizerError, match="no chat template is named 'default'"):
        chat.render(messages(None, "Hi"), None)


@pytest.mark.parametrize(
    ("config", "error"),
    [
        ({"bos_token": "<s>"}, "tokenizer.json has no chat template"),
        ({"chat_template": 7}, "neither a string nor a list"),
        ({"chat_template": "{% if %}"}, "chat template of tokenizer.json does not"),
        ("not json", "tokenizer_config.json is not valid JSON"),
    ],
)
def test_a_tokenizer_without_a_usable_template_is_refused(hub, tmp_path, config, error):
    folder = tokenizer_dir(tmp_path / "tok", {})
    (folder / "tokenizer_config.json").write_text(
        config if isinstance(config, str) else json.dumps(config)
    )

    with pytest.raises(TokenizerError, match=error):
        load_chat_tokenizer(str(folder))


def test_a_jinja2_with_known_sandbox_escapes_is_refused(
    hub, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(importlib.import_module("jinja2"), "__version__", "3.1.5")

    with pytest.raises(TokenizerError, match=r"jinja2 3\.1\.6 or later.*3\.1\.5"):
        load_chat_tokenizer(str(tokenizer_dir(tmp_path / "tok")))

    monkeypatch.setitem(sys.modules, "jinja2", None)
    with pytest.raises(TokenizerError, match="needs the 'jinja2' package.*tokenizer"):
        load_chat_tokenizer(str(tmp_path / "tok"))


class RemoteEntryNotFoundError(Exception):
    """Named as huggingface_hub names a 404 for one file."""


class LocalEntryNotFoundError(FileNotFoundError):
    """Named as huggingface_hub names a file offline mode never cached."""


class OfflineModeIsEnabled(ConnectionError):
    """Named as huggingface_hub names any request made with HF_HUB_OFFLINE."""


def test_a_repo_reads_every_file_from_the_tokenizers_commit(hub, tmp_path):
    snapshot = tokenizer_dir(tmp_path / "snapshots" / COMMIT)
    hub.files = {
        name: snapshot / name for name in ("tokenizer.json", "tokenizer_config.json")
    }
    hub.error = RemoteEntryNotFoundError("404 Client Error: Entry Not Found")

    chat = load_chat_tokenizer("org/model", "v1")

    assert chat.render(messages(None, "Hi"), None).startswith("<s><user>Hi")
    assert hub.listed == [("additional_chat_templates", COMMIT)]
    assert hub.downloads == [
        ("tokenizer.json", "v1"),
        ("tokenizer_config.json", COMMIT),
        ("chat_template.jinja", COMMIT),
        ("special_tokens_map.json", COMMIT),
    ]
    identity = chat.to_dict()
    assert (identity["name"], identity["revision"], identity["commit"]) == (
        "org/model",
        "v1",
        COMMIT,
    )


def test_offline_a_file_is_absent_only_when_the_cache_recorded_a_404(hub, tmp_path):
    snapshot = tokenizer_dir(tmp_path / "snapshots" / COMMIT)
    hub.files = {
        name: snapshot / name for name in ("tokenizer.json", "tokenizer_config.json")
    }
    hub.error = LocalEntryNotFoundError("cannot find the requested files")

    hub.cached = object()  # huggingface_hub's marker for a cached 404
    chat = load_chat_tokenizer("org/model")
    assert list(chat.template.files) == ["tokenizer_config.json"]

    hub.cached = None
    with pytest.raises(
        TokenizerError, match="could not fetch chat_template.jinja from org/model@a"
    ):
        load_chat_tokenizer("org/model")

    hub.error = RuntimeError("503 Service Unavailable")
    with pytest.raises(TokenizerError, match="503 Service Unavailable"):
        load_chat_tokenizer("org/model")


def test_a_repo_reads_the_named_template_files_at_the_tokenizers_commit(hub, tmp_path):
    snapshot = tokenizer_dir(tmp_path / "snapshots" / COMMIT)
    (snapshot / "additional_chat_templates").mkdir()
    tool_use = "additional_chat_templates/tool_use.jinja"
    (snapshot / tool_use).write_text("{{ tools | length }} tools")
    hub.files = {
        name: snapshot / name
        for name in ("tokenizer.json", "tokenizer_config.json", tool_use)
    }
    hub.error = RemoteEntryNotFoundError("404 Client Error: Entry Not Found")
    hub.tree = [tool_use]

    chat = load_chat_tokenizer("org/model")
    assert chat.render(messages(None, "Hi"), TOOLS) == "1 tools"
    assert (tool_use, COMMIT) in hub.downloads

    # Offline, the cached snapshot's folder is listed, as transformers lists it.
    hub.tree = OfflineModeIsEnabled("Cannot reach https://huggingface.co")
    hub.error = LocalEntryNotFoundError("cannot find the requested files")
    hub.cached = object()
    hub.cache = {"tokenizer.json": str(snapshot / "tokenizer.json")}
    chat = load_chat_tokenizer("org/model")
    assert chat.render(messages(None, "Hi"), TOOLS) == "1 tools"

    # Any other failure to list is refused rather than read as no files.
    hub.tree = RuntimeError("502 Bad Gateway")
    with pytest.raises(
        TokenizerError,
        match="could not list additional_chat_templates/ in org/model@a+: 502",
    ):
        load_chat_tokenizer("org/model")

    hub.tree = [tool_use, "additional_chat_templates/gone.jinja"]
    with pytest.raises(TokenizerError, match="lists additional_chat_templates/gone"):
        load_chat_tokenizer("org/model")


# --- Reconciliation in the report ----------------------------------------------


def with_prompt_tokens(chunks: list[bytes], prompt_tokens: int | None) -> list[bytes]:
    """``chunks`` with the final chunk's usage set, or removed for None."""
    updated = []
    for chunk in chunks:
        text = chunk.decode()
        if text.startswith("data: {"):
            data = json.loads(text.removeprefix("data: "))
            if any(choice.get("finish_reason") for choice in data["choices"]):
                data.pop("usage", None)
                if prompt_tokens is not None:
                    data["usage"] = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 7,
                        "total_tokens": prompt_tokens + 7,
                    }
                chunk = sse(data)
        updated.append(chunk)
    return updated


class Counting:
    """Each provider reports the local count of what it was sent, plus an offset."""

    def __init__(
        self, chat: ChatTokenizer, offsets: Mapping[str, Sequence[int | None]]
    ) -> None:
        self.offsets: dict[str, Iterator[int | None]] = {
            label: iter(values) for label, values in offsets.items()
        }
        self.chat = chat

    def __call__(self, spec: Any) -> Any:
        outer = self

        class Transport:
            def open_stream(self, request: HTTPRequest) -> FakeResponse:
                body = json.loads(request.body)
                offset = next(outer.offsets[spec.label])
                count = outer.chat.count(body["messages"], body.get("tools"))
                chunks = (
                    tool_call_stream("refund_order", '{"order_id": "A-17"}')
                    if "tools" in body
                    else answer_stream(GOOD_JSON_ANSWER)
                )
                return FakeResponse(
                    with_prompt_tokens(
                        chunks, None if offset is None else count + offset
                    )
                )

        return Transport


@pytest.fixture
def bundle(tmp_path: Path) -> Bundle:
    return build_manifest(tmp_path, context_tiers=TIERS)


def three_providers(system_prompt: str | None = "Answer in JSON.") -> dict[str, Any]:
    data = config_dict(
        **({} if system_prompt is None else {"system_prompt": system_prompt})
    )
    data["providers"].append({**data["providers"][1], "label": "mixed"})
    return data


def test_each_providers_prompt_tokens_are_set_beside_the_local_count(
    hub, tmp_path, bundle
):
    chat = load_chat_tokenizer(str(tokenizer_dir(tmp_path / "tok")))
    config = make_config(three_providers())
    output_dir = tmp_path / "out"
    run(
        config,
        bundle,
        output_dir,
        Counting(chat, {"ref": [0, 0, 0], "cand": [12] * 3, "mixed": [None, 5, -2]}),
    )
    assert "tokenizer_reconciliation" not in report(config, bundle, output_dir)

    document = report(config, bundle, output_dir, tokenizer=chat)

    section = document["tokenizer_reconciliation"]
    assert section["tokenizer"]["chat_template"]["files"][0]["file"] == (
        "tokenizer_config.json"
    )
    assert section["first_problem"] is None
    providers = {item["label"]: item for item in section["providers"]}
    assert providers["ref"] == {
        "label": "ref",
        "compared": 3,
        "not_reported": 0,
        "not_counted": 0,
        "exact": 3,
        "pattern": "matches",
        "median_difference": 0,
        "min_difference": 0,
        "max_difference": 0,
        "most_common": [{"difference": 0, "rows": 3}],
    }
    assert (providers["cand"]["pattern"], providers["cand"]["exact"]) == (
        "constant_offset",
        0,
    )
    assert providers["mixed"]["pattern"] == "varies"
    assert providers["mixed"]["not_reported"] == 1
    assert by_label(document)["ref"]["rows"]["trusted"] == 3
    lines = render_text(document).splitlines()
    start = lines.index(
        "  prompt tokens against tokenizer.json, chat template from "
        "tokenizer_config.json:"
    )
    assert lines[start + 1 : start + 4] == [
        "    ref: 3/3 match",
        "    cand: 0/3 match; every row +12",
        "    mixed: 0/2 match; -2 to +5, median +1.5; 1 without prompt_tokens",
    ]

    # A template that cannot render the rows counts none of them.
    (tmp_path / "tok" / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ raise_exception('no system role') }}"})
    )
    failing = report(
        config,
        bundle,
        output_dir,
        tokenizer=load_chat_tokenizer(str(tmp_path / "tok")),
    )
    section = failing["tokenizer_reconciliation"]
    assert [item["not_counted"] for item in section["providers"]] == [3, 3, 2]
    assert section["first_problem"].endswith(": no system role")
    assert "    ref: no row to compare; 3 not counted" in render_text(failing)


def test_tool_call_rows_are_counted_with_the_tools_they_offered(hub, tmp_path):
    matrix_dir = tmp_path / "matrix"
    write_matrix(
        generate_matrix(
            model_id="local/test-model",
            model_family="qwen3_next",
            output_dir=str(matrix_dir),
            workload_pack=WorkloadPack.from_dict(REFUND_TOOL_PACK),
            context_tiers=(ContextTier.TIER_2K,),
            mtp_depths=(2,),
        )
    )
    matrix_path = matrix_dir / "manifest.json"
    tool_bundle = (MatrixManifest.read_json(matrix_path), matrix_dir, matrix_path)
    chat = load_chat_tokenizer(str(tokenizer_dir(tmp_path / "tok")))
    config = make_config()
    run(
        config, tool_bundle, tmp_path / "out", Counting(chat, {"ref": [0], "cand": [3]})
    )

    section = report(config, tool_bundle, tmp_path / "out", tokenizer=chat)[
        "tokenizer_reconciliation"
    ]

    assert [(item["exact"], item["pattern"]) for item in section["providers"]] == [
        (1, "matches"),
        (0, "constant_offset"),
    ]


def test_cli_report_counts_with_a_tokenizer_and_checks_its_flags(
    hub, tmp_path, bundle, capsys, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(ENV_VAR, API_KEY)
    data = config_dict()
    config_path = tmp_path / "providers.json"
    config_path.write_text(json.dumps(data))
    output_dir = tmp_path / "out"
    folder = tokenizer_dir(tmp_path / "tok")
    chat = load_chat_tokenizer(str(folder))
    run(
        make_config(data),
        bundle,
        output_dir,
        Counting(chat, {"ref": [0] * 3, "cand": [4] * 3}),
    )

    assert (
        invoke("report", config_path, bundle, output_dir, "--tokenizer", str(folder))
        == 0
    )
    out = capsys.readouterr().out
    assert "    cand: 0/3 match; every row +4" in out
    written = json.loads((output_dir / "verify_report.json").read_text())
    assert written["tokenizer_reconciliation"]["providers"][0]["exact"] == 3

    for extra, error in (
        (("--tokenizer-revision", "main"), "--tokenizer-revision needs --tokenizer"),
        (("--tokenizer", str(tmp_path)), "directory has no tokenizer.json"),
        (
            ("--tokenizer", str(folder), "--tokenizer-revision", API_KEY),
            "appears in --tokenizer-revision",
        ),
    ):
        assert invoke("report", config_path, bundle, output_dir, *extra) == 1
        err = capsys.readouterr().err
        assert error in err and API_KEY not in err
