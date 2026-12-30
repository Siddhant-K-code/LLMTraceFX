# Workloads, tuning and optimization

A workload matrix pins the prompts, graders and run settings, so a
result can be checked, resumed and compared. `tune` and `optimize` read
only verified results.

## Verification and resumability

The workload catalog covers code completion, structured JSON, and prose
reasoning across pinned context tiers. A workload pack replaces it with your own
prompts (see [Your own workloads](#your-own-workloads)). `workloads
generate-matrix` writes the prompts, hashes, runner configs, and planned
commands without loading a model.

`workloads run` and `workloads run-api` verify that the prompt, workload
version, run binding, and artifact hashes still match. A complete hash-matching
run is resumed by default. Failed, partial, mismatched, and unsupported rows
remain visible instead of being scored as successes.

## Run a matrix

Generate a matrix for an existing model:

```bash
uv run llmtracefx-optimizer workloads generate-matrix \
  --model-id organization/model \
  --model-family qwen3_next \
  --target-model-path /existing/local/mlx/model \
  --output-dir output/matrix
```

Inspect execution without loading the model:

```bash
uv run llmtracefx-optimizer workloads run \
  --matrix output/matrix/manifest.json \
  --model-path /existing/local/mlx/model \
  --output-dir output/results \
  --mode autoregressive \
  --dry-run
```

Remove `--dry-run` to execute the selected MLX rows. Re-running the same command
resumes complete hash-matching rows. Pass `--no-resume` only when a deliberate
rerun is required.

## Your own workloads

The built-in catalog has three small workloads. To measure prompts that look
like your traffic, write a JSON workload pack and pass it to
`generate-matrix`. Start from
[`examples/optimizer/workload-pack-support-triage.json`](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/examples/optimizer/workload-pack-support-triage.json),
or from
[`examples/optimizer/workload-pack-provider-audit.json`](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/examples/optimizer/workload-pack-provider-audit.json)
to check that a provider keeps the whole context, returns schema-valid JSON
and makes well-formed function calls:

```bash
uv run llmtracefx-optimizer workloads validate-pack my-pack.json
uv run llmtracefx-optimizer workloads generate-matrix \
  --model-id organization/model \
  --model-family qwen3_next \
  --target-model-path /existing/local/mlx/model \
  --workload-pack my-pack.json \
  --output-dir output/matrix
```

Each workload uses one of five graders, all of which only read the answer:

- `structured_json`: the answer must contain a JSON object with every
  `required_fields` key, and each key named in `field_types` must have that
  type (`str`, `int`, `float`, `bool`, `list` or `dict`).
- `prose_reasoning`: `expected_answer_pattern` is a case-insensitive regex
  searched in the answer. Anchor it with `^` when the answer must come first.
- `needle_at_depth`: the `needle` sentence is planted in the context filler
  at `depth`, from 0 (the start) to 1 (just before `base_prompt`), and the
  answer must contain `needle_value`, ignoring case. The filler grows with the
  context tier, so a needle found at 2k but missed at 16k points at truncation
  or a smaller context limit than advertised. `needle_value` must appear in
  `needle` and must not appear in `base_prompt` or the filler, so the answer
  cannot find it anywhere else.
- `json_schema`: the answer's JSON (the whole answer, a fenced block, or the
  outermost object or array) must satisfy `schema`. `NaN` and `Infinity` are
  not JSON, so an answer using them fails. The supported keywords are
  `type`, `enum`, `required`, `properties`, `additionalProperties` (`true` or
  `false`), `items` (one schema), `minLength`/`maxLength` and
  `minimum`/`maximum`, plus the annotations `title`, `description`,
  `examples`, `default`, `$schema` and `$comment`. `integer` accepts `2.0`, and
  `true` is never a number or equal to `1`.
- `tool_call`: the model is offered `tools` (each a `name`, an optional
  `description` and `parameters`, an object schema in the same subset) and
  must call one. The first call must name `expected_tool`, its arguments must
  be a JSON object that satisfies that tool's `parameters`, and each key in
  `expected_arguments` must have that exact value. Further calls are noted but
  not graded. The calls come from the streamed `tool_calls` deltas, so these
  workloads run only through `workloads run-api`; `workloads run` reports them
  as unsupported. The tool definitions count toward the budget gate's input
  bound, and `api_evidence.json` records the calls with credentials redacted.

The rules are strict on purpose:

- `code_completion` workloads are refused, because grading one runs code from
  the pack. A pack, or a manifest that embeds one, can never run code.
- Unknown keys, unknown type names, regexes that do not compile, schema
  keywords outside the subset (`$ref`, `pattern`, `oneOf` and so on), duplicate
  ids and ids that reuse a built-in catalog id are errors, not warnings. A
  grader that skipped what it cannot check would pass answers it should fail.
- A workload's effective version is its declared version plus a digest of its
  content, for example `1+9f89871460bb`. Editing a prompt or grader without
  bumping `version` still changes it, so resume never reuses an answer graded
  by the old definition and `compare` never pairs the two runs.

`generate-matrix` embeds the whole pack and its SHA-256 in `manifest.json`.
`workloads run` and `workloads run-api` read the workloads from there, so they
need no pack flag, and an embedded pack edited by hand is refused. Use
`workloads list --workload-pack` and `workloads evaluate --workload-pack` to
inspect a pack or grade a saved answer.

For a hosted API, use `workloads run-api`. Its `--dry-run` validates selection,
endpoint configuration, and credential handling without a request:

```bash
uv run llmtracefx-optimizer workloads run-api \
  --matrix output/matrix/manifest.json \
  --output-dir output/api-results \
  --provider provider-name \
  --endpoint https://provider.example/v1/chat/completions \
  --model-id provider-model-id \
  --api-key-env PROVIDER_API_KEY \
  --mode autoregressive \
  --dry-run
```

For vLLM or SGLang, add `--stream-include-usage` to request token counts in
the stream (`stream_options.include_usage`). Without provider-reported usage,
the record has no token counts or token rates. The option is off by default.
Changing it changes the request plan, so a previous run with a different
setting will be sent again and replace the row’s `final_record.json` and
collected evidence. Use a separate `--output-dir` to keep both runs.
Check the plan with `--dry-run` first.

`--engine-probe vllm|sglang` and `--engine-config FILE` record the serving
engine's own settings in each row, for `compare-ab` to check; see
[Server-side engine settings](compare.md#server-side-engine-settings).
`--top-logprobs K` records per-token logprobs; see
[Per-token logprobs](compare.md#per-token-logprobs).

With `--budget-plan`, `--budget-ledger`, and `--budget-request-id`, each
request is claimed in a sealed ledger at its full price ceiling before any
network I/O. A ledger entry is `planned`, `attempted`, `completed`, `failed`, or
`abandoned`. A request ID is never attempted twice. A `failed` request blocks
later requests for its model permanently. An `attempted` request whose process
died before settlement also blocks its model, until an operator records it:

```bash
uv run llmtracefx-optimizer workloads abandon-budget-request \
  --budget-plan budget-plan.json \
  --budget-ledger budget-ledger.json \
  --budget-request-id request-id \
  --reason "runner was killed before settlement"
```

The entry becomes `abandoned`, keeps its full ceiling charged, and the reason
is appended to the ledger events. That request ID can never be retried.

Then run `tune`, `tune-report`, or `optimize` against the verified result
directory. The example policy files under `examples/optimizer/` are labelled
examples and contain no benchmark claim.

## Tune within one target

`tune` reads existing `verification.json` and `final_record.json` files. It
does not load a model or execute a benchmark. A policy chooses one objective
and can constrain pass rate, quality metric, peak memory, latency, provenance,
repetition count, and coefficient of variation.

```bash
uv run llmtracefx-optimizer tune \
  --results output/results \
  --policy examples/optimizer/tune-policy-fastest-under-20gb-m5-pro.json \
  --output output/tune-report.json \
  --explain

uv run llmtracefx-optimizer tune-report \
  --input output/tune-report.json \
  --output output/tune-report.html
```

The HTML report is a deterministic, self-contained view with inline CSS, no
JavaScript, and no CDN. Local paths are redacted unless `--include-paths` is
set.

## Optimize an approved path

`optimize` composes matrix execution, tuning, and optional HTML rendering. Its
`--dry-run` path lists selected rows, blockers, and expected artifacts without
loading a model or tuning:

```bash
uv run llmtracefx-optimizer optimize \
  --matrix output/quickstart/matrix/manifest.json \
  --model-path /existing/local/mlx/model \
  --results output/results \
  --policy examples/optimizer/tune-policy-fastest-under-20gb-m5-pro.json \
  --dry-run
```
