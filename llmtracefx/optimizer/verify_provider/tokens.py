"""Count each row's prompt tokens locally and set them beside the providers'.

``report --tokenizer`` loads the model's ``tokenizer.json`` and chat
template, renders each trusted row's messages and tools through that
template the way Hugging Face transformers does (vLLM and SGLang call the
same code), encodes the text without adding special tokens, and subtracts
that count from the ``usage.prompt_tokens`` each provider reported for the
row.

A provider serving this tokenizer and template reports the local count
exactly. A constant difference is text the server adds to, or leaves out
of, every request: a default system prompt, a BOS token the template does
not write, a date line. A difference that varies from row to row points
at a different tokenizer or template. Nothing here changes a verdict; it
is evidence for reading one.

A chat template is code from the model repo, so it is rendered in Jinja's
immutable sandbox with the globals transformers provides, and jinja2
older than 3.1.6, which has known sandbox escapes, is refused.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from .._artifact_io import (
    MAX_EVIDENCE_ARTIFACT_BYTES,
    ArtifactReadError,
    read_bounded_regular_text,
)
from ..collectors._shared import sha256_text
from ..replay.tokenizer import (
    INSTALL_HINT,
    ReplayTokenizer,
    TokenizerError,
    _first_line,
    _import,
    _local_file,
    _version,
    fetch_optional_file,
    list_optional_folder,
    load_tokenizer,
)
from ..workloads.api_verify import _resolve_path, _workload_tools
from ..workloads.matrix import MatrixEntry, MatrixManifest
from ..workloads.packs import resolve_workload
from .config import ProviderSpec

CHAT_TEMPLATE_FILE = "chat_template.jinja"
#: Named templates beside chat_template.jinja, one ``<name>.jinja`` each.
CHAT_TEMPLATE_DIR = "additional_chat_templates"
TOKENIZER_CONFIG_FILE = "tokenizer_config.json"
SPECIAL_TOKENS_MAP_FILE = "special_tokens_map.json"
MAX_TEMPLATE_FILE_BYTES = 16 * 1024 * 1024
MIN_JINJA2 = (3, 1, 6)
#: The named special tokens transformers passes to every template.
SPECIAL_TOKENS = (
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
)
DEFAULT_TEMPLATE = "default"
TOOL_TEMPLATE = "tool_use"
MOST_COMMON_SHOWN = 5
_REASON_CHARS = 200
#: Said of a private row that could not be counted, which names no workload.
WITHHELD_PROBLEM = "a row of the private share, not named until the reveal"

COUNTED = (
    "each row's system prompt (when the provider sets one), user prompt and "
    "tools, rendered through the chat template with add_generation_prompt "
    "and encoded without adding special tokens"
)


@dataclass(frozen=True)
class ChatTemplate:
    files: Mapping[str, str]
    """The sha256 of each file the templates came from, by repo path."""
    sources: Mapping[str, str]
    """Template text by name; a single template is named ``default``."""
    special_tokens: Mapping[str, str]


@dataclass(frozen=True)
class ChatTokenizer:
    tokenizer: ReplayTokenizer
    template: ChatTemplate
    compiled: Mapping[str, Any]
    renderer_version: str | None

    def render(
        self,
        messages: Sequence[Mapping[str, str]],
        tools: Sequence[Mapping[str, Any]] | None,
    ) -> str:
        # transformers picks the tool_use template whenever tools are passed.
        if tools is not None and TOOL_TEMPLATE in self.compiled:
            name = TOOL_TEMPLATE
        elif DEFAULT_TEMPLATE in self.compiled:
            name = DEFAULT_TEMPLATE
        else:
            raise TokenizerError(
                f"no chat template is named '{DEFAULT_TEMPLATE}'"
                + ("" if tools is None else f" or '{TOOL_TEMPLATE}'")
            )
        # A JSON round trip hands the template plain data and nothing else.
        rendered: str = self.compiled[name].render(
            messages=json.loads(json.dumps(list(messages))),
            tools=None if tools is None else json.loads(json.dumps(list(tools))),
            documents=None,
            add_generation_prompt=True,
            **self.template.special_tokens,
        )
        return rendered

    def count(
        self,
        messages: Sequence[Mapping[str, str]],
        tools: Sequence[Mapping[str, Any]] | None,
    ) -> int:
        text = self.render(messages, tools)
        return len(self.tokenizer.encoder.encode_batch([text])[0])

    def to_dict(self) -> dict[str, Any]:
        identity = self.tokenizer.identity.to_dict()
        identity.update(
            special_tokens="only those the chat template writes",
            chat_template={
                "files": [
                    {"file": file, "sha256": digest}
                    for file, digest in self.template.files.items()
                ],
                "templates": sorted(self.template.sources),
                "renderer": "jinja2",
                "renderer_version": self.renderer_version,
            },
        )
        return identity


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def _environment() -> Any:
    """A sandboxed Jinja environment set up as transformers sets up its own."""
    jinja2 = _import("jinja2")
    version = str(getattr(jinja2, "__version__", "0"))
    if _version_tuple(version) < MIN_JINJA2:
        raise TokenizerError(
            f"--tokenizer needs jinja2 3.1.6 or later to render a chat template "
            f"in a sandbox without known escapes, and {version} is installed; "
            f"{INSTALL_HINT}"
        )
    sandbox = _import("jinja2.sandbox")
    ext = _import("jinja2.ext")
    Extension: Any = ext.Extension
    Namespace: Any = _import("jinja2.utils").Namespace

    class Generation(Extension):
        """``{% generation %}`` marks assistant text; it renders as is."""

        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    class TemplateDict:
        def __call__(self, *args: Any, **kwargs: Any) -> dict[Any, Any]:
            return dict(*args, **kwargs)

        def fromkeys(self, *args: Any, **kwargs: Any) -> dict[Any, Any]:
            return dict.fromkeys(*args, **kwargs)

    class TemplateNamespace(Namespace):
        """A namespace that refuses underscore names, which reach internals."""

        # self is positional-only so a template can pass self= as a key.
        def __init__(self, /, *args: Any, **kwargs: Any) -> None:
            attrs = dict(*args, **kwargs)
            for name in attrs:
                TemplateNamespace._check_name(name)
            Namespace.__init__(self, attrs)

        def __setitem__(self, name: Any, value: Any) -> None:
            TemplateNamespace._check_name(name)
            Namespace.__setitem__(self, name, value)

        @staticmethod
        def _check_name(name: Any) -> None:
            if isinstance(name, str) and name.startswith("_"):
                raise jinja2.exceptions.SecurityError(
                    f"a namespace cannot hold the underscore name {name!r}"
                )

    def raise_exception(message: str) -> None:
        raise jinja2.exceptions.TemplateError(message)

    def tojson(
        value: Any,
        ensure_ascii: bool = False,
        indent: int | None = None,
        separators: tuple[str, str] | None = None,
        sort_keys: bool = False,
    ) -> str:
        # Jinja's own filter escapes HTML and sorts keys; transformers' does not.
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    def strftime_now(pattern: str) -> str:
        return datetime.now().strftime(pattern)

    environment = sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, ext.loopcontrols]
    )
    environment.filters["tojson"] = tojson
    environment.globals.update(
        raise_exception=raise_exception,
        strftime_now=strftime_now,
        dict=TemplateDict(),
        namespace=TemplateNamespace,
    )
    return environment


def _read_bytes(path: Path) -> bytes:
    try:
        if path.stat().st_size > MAX_TEMPLATE_FILE_BYTES:
            raise TokenizerError(
                f"{path.name} is larger than {MAX_TEMPLATE_FILE_BYTES} bytes"
            )
        return path.read_bytes()
    except OSError as exc:
        raise TokenizerError(f"could not read {path.name}: {exc}") from exc


def _read_object(path: Path, data: bytes) -> dict[str, Any]:
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise TokenizerError(f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise TokenizerError(f"{path.name} is not a JSON object")
    return value


def _sources(value: Any) -> dict[str, str]:
    if isinstance(value, str):
        return {DEFAULT_TEMPLATE: value}
    if isinstance(value, list) and all(
        isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and isinstance(item.get("template"), str)
        for item in value
    ):
        return {item["name"]: item["template"] for item in value}
    raise TokenizerError(
        f"the chat_template in {TOKENIZER_CONFIG_FILE} is neither a string nor "
        "a list of named templates"
    )


def _special_tokens(config: Mapping[str, Any]) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for key in SPECIAL_TOKENS:
        value = config.get(key)
        if isinstance(value, dict):
            value = value.get("content")
        if isinstance(value, str):
            tokens[key] = value
    return tokens


def _chat_template(
    name: str, find: Callable[[str], Path | None], listing: Callable[[], list[str]]
) -> ChatTemplate:
    """Read the templates the way transformers does.

    ``chat_template.jinja`` is the ``default`` template and each
    ``additional_chat_templates/<name>.jinja`` a named one; when any of
    these files exists, they replace the ``chat_template`` in
    ``tokenizer_config.json``. The named special tokens come from the
    config, overridden by ``special_tokens_map.json`` for a config
    without ``added_tokens_decoder``.
    """
    config_path = find(TOKENIZER_CONFIG_FILE)
    config_bytes = b"" if config_path is None else _read_bytes(config_path)
    config = {} if config_path is None else _read_object(config_path, config_bytes)
    sources: dict[str, str] = {}
    files: dict[str, str] = {}
    jinja_files = [(CHAT_TEMPLATE_FILE, DEFAULT_TEMPLATE)] + [
        (f"{CHAT_TEMPLATE_DIR}/{filename}", filename.removesuffix(".jinja"))
        for filename in listing()
        if filename.endswith(".jinja")
    ]
    for file, template_name in jinja_files:
        path = find(file)
        if path is None:
            if file == CHAT_TEMPLATE_FILE:
                continue
            raise TokenizerError(f"{name} lists {file} but it could not be read")
        data = _read_bytes(path)
        try:
            sources[template_name] = data.decode("utf-8")
        except UnicodeError as exc:
            raise TokenizerError(f"{file} is not UTF-8: {exc}") from exc
        files[file] = hashlib.sha256(data).hexdigest()
    if not sources:
        if config.get("chat_template") is None:
            raise TokenizerError(
                f"{name} has no chat template: no {CHAT_TEMPLATE_FILE}, no "
                f"{CHAT_TEMPLATE_DIR}/ and no chat_template in "
                f"{TOKENIZER_CONFIG_FILE}"
            )
        sources = _sources(config["chat_template"])
        files[TOKENIZER_CONFIG_FILE] = hashlib.sha256(config_bytes).hexdigest()
    special = _special_tokens(config)
    if "added_tokens_decoder" not in config:
        map_path = find(SPECIAL_TOKENS_MAP_FILE)
        if map_path is not None:
            special.update(
                _special_tokens(_read_object(map_path, _read_bytes(map_path)))
            )
    return ChatTemplate(files=files, sources=sources, special_tokens=special)


def load_chat_tokenizer(spec: str, revision: str | None = None) -> ChatTokenizer:
    """Load ``tokenizer.json`` and the chat template beside it.

    ``spec`` is a local ``tokenizer.json``, a directory holding one, or a
    Hugging Face repo id. Repo files are read from the commit the
    tokenizer came from, so all of them belong to one snapshot.
    """
    environment = _environment()
    tokenizer = load_tokenizer(spec, revision)
    local = _local_file(spec)
    find: Callable[[str], Path | None]
    listing: Callable[[], list[str]]
    if local is not None:
        folder = local.parent

        def find(filename: str) -> Path | None:
            path = folder / filename
            return path if path.is_file() else None

        def listing() -> list[str]:
            path = folder / CHAT_TEMPLATE_DIR
            try:
                return sorted(p.name for p in path.iterdir()) if path.is_dir() else []
            except OSError as exc:
                raise TokenizerError(
                    f"could not list {CHAT_TEMPLATE_DIR}/: {exc}"
                ) from exc

    else:
        pinned = tokenizer.identity.commit or revision

        def find(filename: str) -> Path | None:
            return fetch_optional_file(spec, filename, pinned)

        def listing() -> list[str]:
            return list_optional_folder(spec, CHAT_TEMPLATE_DIR, pinned)

    template = _chat_template(tokenizer.identity.name, find, listing)
    try:
        compiled = {
            name: environment.from_string(source)
            for name, source in template.sources.items()
        }
    except Exception as exc:  # any jinja2 TemplateSyntaxError
        raise TokenizerError(
            f"the chat template of {tokenizer.identity.name} does not compile: "
            f"{_first_line(exc)}"
        ) from exc
    return ChatTokenizer(
        tokenizer=tokenizer,
        template=template,
        compiled=compiled,
        renderer_version=_version("jinja2"),
    )


def _messages(system_prompt: str | None, prompt: str) -> list[dict[str, str]]:
    """The messages a verify-provider row sends; see ``_build_messages``."""
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def _count_row(
    tokenizer: ChatTokenizer,
    entry: MatrixEntry,
    *,
    manifest: MatrixManifest,
    manifest_dir: Path,
    system_prompt: str | None,
) -> int | str:
    """The row's local count, or why it could not be counted."""
    try:
        prompt = read_bounded_regular_text(
            _resolve_path(entry.prompt_path, base_dir=manifest_dir),
            MAX_EVIDENCE_ARTIFACT_BYTES,
        )
    except (OSError, ArtifactReadError):
        return f"{entry.run_id}: the prompt file is unreadable"
    if sha256_text(prompt) != entry.prompt.prompt_hash:
        return f"{entry.run_id}: the prompt file no longer matches the matrix"
    try:
        workload = resolve_workload(entry.workload_id, manifest.workload_pack)
    except KeyError:
        return f"{entry.run_id}: unknown workload {entry.workload_id!r}"
    tools = _workload_tools(workload)
    try:
        return tokenizer.count(_messages(system_prompt, prompt), tools)
    except Exception as exc:  # a template can raise anything
        return f"{entry.run_id}: {_first_line(exc)[:_REASON_CHARS]}"


def _agreement(
    label: str, differences: Sequence[int], *, not_reported: int, not_counted: int
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "label": label,
        "compared": len(differences),
        "not_reported": not_reported,
        "not_counted": not_counted,
    }
    if not differences:
        return summary
    tally = Counter(differences)
    ranked = sorted(tally.items(), key=lambda item: (-item[1], item[0]))
    summary.update(
        exact=tally[0],
        pattern=(
            "matches"
            if set(tally) == {0}
            else "constant_offset" if len(tally) == 1 else "varies"
        ),
        median_difference=statistics.median(differences),
        min_difference=min(differences),
        max_difference=max(differences),
        most_common=[
            {"difference": difference, "rows": rows}
            for difference, rows in ranked[:MOST_COMMON_SHOWN]
        ],
    )
    return summary


class ReportedRow(Protocol):
    """What ``reconcile`` reads of one of the report's rows."""

    @property
    def prompt_tokens(self) -> int | None:
        """The prompt tokens the provider reported, when it did."""


class ProviderRows(Protocol):
    """What ``reconcile`` reads of the report's ``ProviderEvidence``."""

    @property
    def spec(self) -> ProviderSpec:
        """The provider these rows came from."""

    @property
    def rows(self) -> Mapping[str, ReportedRow]:
        """Each trusted row, by run id."""


def reconcile(
    evidence: Sequence[ProviderRows],
    tokenizer: ChatTokenizer,
    *,
    manifest: MatrixManifest,
    manifest_dir: Path,
    withheld: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Each provider's ``prompt_tokens`` minus the local count, row by row.

    A row in ``withheld``, one of a private share's, is never named.
    """
    entries = {entry.run_id: entry for entry in manifest.entries}
    local: dict[tuple[str | None, str], int | str] = {}
    first_problem: str | None = None
    providers: list[dict[str, Any]] = []
    for provider in evidence:
        system_prompt = provider.spec.binding.system_prompt
        differences: list[int] = []
        not_reported = not_counted = 0
        for run_id, row in provider.rows.items():
            if row.prompt_tokens is None:
                not_reported += 1
                continue
            key = (system_prompt, run_id)
            if key not in local:
                entry = entries.get(run_id)
                local[key] = (
                    f"{run_id}: not in the matrix"
                    if entry is None
                    else _count_row(
                        tokenizer,
                        entry,
                        manifest=manifest,
                        manifest_dir=manifest_dir,
                        system_prompt=system_prompt,
                    )
                )
            counted = local[key]
            if isinstance(counted, str):
                not_counted += 1
                first_problem = first_problem or (
                    WITHHELD_PROBLEM if run_id in withheld else counted
                )
                continue
            differences.append(row.prompt_tokens - counted)
        providers.append(
            _agreement(
                provider.spec.label,
                differences,
                not_reported=not_reported,
                not_counted=not_counted,
            )
        )
    return {
        "tokenizer": tokenizer.to_dict(),
        "counted": COUNTED,
        "providers": providers,
        "first_problem": first_problem,
    }


def _signed(value: float) -> str:
    return f"{value:+g}"


def render_lines(
    section: Mapping[str, Any], printable: Callable[[str], str]
) -> list[str]:
    """The report's text lines for a reconciliation section."""
    identity = section["tokenizer"]
    name = printable(identity["name"])
    if identity.get("commit"):
        name += f" (commit {identity['commit'][:12]})"
    lines = [
        "",
        f"  prompt tokens against {name}, chat template from "
        + ", ".join(
            printable(item["file"]) for item in identity["chat_template"]["files"]
        )
        + ":",
    ]
    for provider in section["providers"]:
        compared = provider["compared"]
        if not compared:
            text = "no row to compare"
        else:
            text = f"{provider['exact']}/{compared} match"
            if provider["pattern"] == "constant_offset":
                text += f"; every row {_signed(provider['min_difference'])}"
            elif provider["pattern"] == "varies":
                common = provider["most_common"][0]
                text += (
                    f"; {_signed(provider['min_difference'])} to "
                    f"{_signed(provider['max_difference'])}, median "
                    f"{_signed(provider['median_difference'])}"
                )
                if common["rows"] > 1:
                    text += (
                        f", most often {_signed(common['difference'])} "
                        f"({common['rows']} rows)"
                    )
        notes = [
            f"{provider[key]} {label}"
            for key, label in (
                ("not_reported", "without prompt_tokens"),
                ("not_counted", "not counted"),
            )
            if provider[key]
        ]
        if notes:
            text += "; " + ", ".join(notes)
        lines.append(f"    {provider['label']}: {text}")
    if section["first_problem"]:
        lines.append(
            f"    first row not counted: {printable(section['first_problem'])}"
        )
    return lines
