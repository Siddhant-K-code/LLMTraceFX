# Trace replay

`replay` sends a published arrival trace to an OpenAI-compatible endpoint at
the times the trace records. Nine formats are read, each named with
`--format` and never guessed from the file:

- `mooncake`: Mooncake JSONL with `timestamp` (ms), `input_length`,
  `output_length` and `hash_ids` (one id per 512-token block by default, see
  `--block-size`).
- `burstgpt`: the BurstGPT CSV (`Timestamp`, `Model`, `Request tokens`,
  `Response tokens`, `Total tokens`, `Log Type`). Rows with zero tokens are
  refused unless `--exclude-failed` drops and counts them.
- `burstgpt-sessions`: the v2.0 `BurstGPT_3.csv` files
  ([README at d895a53](https://github.com/HPMLL/BurstGPT/blob/d895a53bb7b8ec137d0d2fe203b335835a78c10a/README.md#schema)),
  replayed as sessions. Rows with the same `Session ID` form one session; a
  row with an empty `Session ID` (every API log row) is a session of one
  request. `Timestamp` plus `Elapsed time` is a request's recorded end.
  `--model` and `--log-type` must keep whole sessions: some conversations
  switch between ChatGPT and GPT-4, so a filter that keeps part of one is
  refused. BurstGPT records no cached tokens and does not say whether
  `Request tokens` includes earlier turns, so both are recorded as unresolved
  and turns share no prompt prefix.
- `aiperf-single-turn`: AIPerf `single_turn` JSONL with `timestamp` (ms),
  `text` and `output_length`. This covers ShareGPT-style prompts with arrival
  times.
- `aiperf-multi-turn`: AIPerf `multi_turn` JSONL. Lines with the same
  `session_id` form one session. A session's first turn is sent at its
  `timestamp`; each later turn waits for the previous one to complete, then
  for its `delay` or until its `timestamp`. Its prompt resends the earlier
  turns, with synthetic answers whose length is each turn's `output_length`.
  Select with `--max-sessions`; `--max-requests` is refused because it would
  cut a session. Mooncake has no multi-turn format, so its conversation trace
  is read with `mooncake`.
- `weka`: Weka's Claude Code session traces
  ([spec](https://github.com/callanjfox/agentic-coding-analysis/blob/15e88f72f902c7852c330caf2cc11722e5dbc1aa/docs/TRACE_FORMAT.md)),
  one conversation per line with its `block_size` and a `requests` list of
  `t` (s), `in`, `out`, `hash_ids` and `api_time`. A conversation is a session.
  Its `hash_ids` name blocks within that conversation only, so the same id on
  two lines is two different texts. Every conversation in these traces starts
  near `t` 0, so pick a few with `--max-sessions`. Subagent entries, a
  `hash_id_scope` other than `local`, and a `block_size` that differs between
  lines are refused; `--block-size` is refused because the file declares it.
- `otel-genai`: OTLP/JSON trace exports, one `TracesData` per line, read with
  the GenAI semantic conventions
  ([pinned](https://github.com/open-telemetry/semantic-conventions-genai/tree/76e0c19e7fe11dc693fe258642363a438af4d3aa)).
  Each `chat`, `text_completion` or `generate_content` span is one request,
  with `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens` as its
  lengths and its start time as its arrival. Spans of one `traceId` form a
  session. Agent, tool and embedding spans are skipped and counted, and a span
  with token usage but no `gen_ai.operation.name` is refused as ambiguous.
  Deprecated `gen_ai.usage.prompt_tokens` and `completion_tokens` are used
  only when the current name is absent. Failed spans (status `ERROR` or an
  `error.type`) are refused unless `--exclude-failed` drops and counts them.
  Prompt and message attributes are never read.
- `azure-copilot-agent`: the GitHub Copilot coding agent traces in
  `Azure/AzurePublicDataset`
  ([spec at 6ada330](https://github.com/Azure/AzurePublicDataset/blob/6ada3303f998fabc0ce5f7dca2c7cb568e4e77d0/GitHubCopilotCodingAgentDataset2026.md)),
  one session per line with `session_id`, `date` and `turns`. Every LLM call
  in a session's turns is one request, with `tokens.prompt` and
  `tokens.completion` as its lengths. `timestamp` is read as the call's end
  and `timestamp` minus `duration_ms` as its start. The spec does not say
  which it is and the upstream `trace_loader.py` adds the duration instead,
  but read that way 104,758 of 335,594 later calls in the 2026-06-06 day
  overlap the previous call of their session, against 10 read as the end. The per-call `tokens.cached`
  count is kept next to each request as `recorded_cached_prompt_tokens`
  (`trace_declared`) and reported next to the provider's own cached count
  after a run. Calls whose `result` is not `Success`, calls with no token
  counts and calls with zero prompt or completion tokens are refused unless
  `--exclude-failed` drops and counts them. Tool batches are counted, not
  replayed. A day is published as `date.YYYY-MM-DD.tar.gz` holding gzipped
  shards; extract it, then decompress the shards into one file
  (`tar -xzf date.2026-06-06.tar.gz && gunzip -c date=2026-06-06/shard-*.jsonl.gz > day.jsonl`).
  Piping the tar stream straight into `gunzip` stops after the first shards
  and reads a partial day. Some
  sessions in a day file start months before its `date`, and `--start-s`
  windows by session start, so `validate` reports how many do.
- `bailian`: the Qwen Bailian usage traces in
  `alibaba-edu/qwen-bailian-usagetraces-anon`
  ([spec at 5f7439c](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/5f7439c51ec248a0c585f7d90a41a6f57773b912/README.md#data-specification-of-the-traces)),
  one request per line with `chat_id`, `parent_chat_id`, `timestamp` (s),
  `input_length`, `output_length`, `type`, `turn` and `hash_ids` (one id per
  16-token block). A request whose `parent_chat_id` is -1 starts a session;
  each other request follows the request it names, which must come earlier in
  the file, sit one `turn` before it and have no other follow-up.
  `input_length` already includes the earlier turns, so each request is one
  prompt of that length. Bailian hashes each block's content alone, so the
  same id can appear at different positions; only leading ids whose whole
  prefix was seen earlier count as reusable. The trace records no request end
  and no cached tokens, so a later turn waits for the previous one and its
  own recorded start, and both are recorded as unresolved. `type` is counted,
  not filtered. Leave `--block-size` out or pass 16. The files are Git LFS
  objects, so download them from `media.githubusercontent.com`, not
  `raw.githubusercontent.com`.

```bash
# No network: check the file, then write the schedule.
uv run llmtracefx-optimizer replay validate trace.jsonl --format mooncake
uv run llmtracefx-optimizer replay plan trace.jsonl --format mooncake \
  --time-scale 0.5 --max-requests 1000 --output-dir replay-plan

# Send it to a local server.
export LOCAL_KEY=unused
uv run llmtracefx-optimizer replay run trace.jsonl --format mooncake \
  --time-scale 0.5 --max-requests 1000 \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model-id my-model --api-key-env LOCAL_KEY --output-dir replay-run \
  --server-metrics-url http://127.0.0.1:8000/metrics
```

Mooncake, BurstGPT, Weka, OTel, the Copilot agent and Bailian traces give
lengths, not text, so prompts are synthetic. One
word stands in for one token, so the planned prompt length is labelled
`estimated` and the provider's `prompt_tokens` is recorded next to it. Every
Mooncake hash block becomes the same text wherever it appears, so requests
that share leading `hash_ids` share a byte-identical prefix. Prompt text
comes from a salt that is random per run unless `--prompt-salt` is given, so
a replay never hits cache entries left by an earlier one. Prompt text is never
written to disk; only its sha256 is.

In `weka`, `otel-genai`, `burstgpt-sessions`, `azure-copilot-agent` and
`bailian` traces a session's first
request is sent at its recorded start. Each later request waits until the
previous one completes, then for the idle gap the trace recorded between the
previous request's end (`t` plus `api_time`, the span's end, `Timestamp`
plus `Elapsed time`, or a Copilot call's `timestamp`) and its own start. When the trace has
no end for the previous request, or it overlapped this one, the request waits
for the previous one and its own recorded start instead. AIPerf's Weka reader
sends such a request at once; waiting for the recorded start keeps the trace's
spacing. `validate` counts how many requests used each rule. None of these
formats resends earlier turns: each request is one prompt of its recorded input
length. Weka prompts are built from hash blocks like Mooncake's, so requests
in a conversation share their recorded prefix; leftover tokens past the last
hashed block are text unique to that request. Bailian prompts are built
the same way from its 16-token blocks, with ids shared across the whole file,
so a later turn starts with its earlier turns' text. OTel spans carry no block ids,
so their prompts share nothing, and neither do BurstGPT or Copilot agent
turns. The Copilot agent traces record cached tokens but not which text was
cached, so prefix sharing is recorded as unresolved. Concurrent spans of one trace, such as
parallel subagent calls, are sent one after another.

`export otlp` writes one line per run, so exported runs replay as they are.
Each run becomes a session of one request:

```bash
uv run llmtracefx-optimizer export otlp --record run1/record.json \
  --api-evidence run1/api_evidence.json --output run1.otlp.json
cat run1.otlp.json run2.otlp.json > runs.jsonl
uv run llmtracefx-optimizer replay plan runs.jsonl --format otel-genai \
  --output-dir replay-plan
```

Raw session ids, `traceId`s and conversation ids are never written; sessions
are numbered by first arrival.

Cache read, cache write and reasoning token attributes are read too, including
the older `gen_ai.usage.cache_creation.input_tokens` name. The conventions
count them inside the input and output totals, so a span whose parts exceed
its total is refused. Their sums are recorded under
`source.details.recorded_usage_parts`; request sizes still come from the
input and output totals.

`--tokenizer` makes synthetic lengths exact. It takes a Hugging Face repo id
(`--tokenizer-revision` pins a branch, tag or commit), a `tokenizer.json`
file, or a directory holding one, and needs the optional extra
(`uv sync --extra tokenizer`). Prompts then use only words that are one token
each, and every prompt is encoded and checked: it must be exactly the trace's
length, one token per word, so Mooncake block boundaries fall on token
boundaries. A merge between words refuses the plan instead of padding or
trimming. Lengths are labelled `tokenizer_exact` and count the prompt text
only; the chat template and special tokens the server adds are not counted,
and the result reports provider `prompt_tokens` minus the tokenizer count.
The schedule records the tokenizer name, tokenizer.json sha256, revision and
resolved commit. For multi-turn traces each synthetic answer is checked the
same way, and a turn's count is the sum of its messages, each encoded on its
own.

`--time-scale` multiplies every gap between arrivals. `--start-s`, `--end-s`
and `--max-requests` choose a window. `max_tokens` is the trace's output
length; `--ignore-eos` asks vLLM and SGLang to generate all of it. `run`
refuses a non-loopback endpoint unless `--allow-remote-load` is given, because
it can send thousands of requests.

`run` writes `replay_schedule.json`, `replay_requests.jsonl` (one line per
request, with its scheduled, sent and completed offsets, TTFT, E2E and token
counts) and `replay_result.json`. The result records the trace sha256, the
selection and scaling, dispatch lag percentiles, and a fidelity verdict:
`faithful` when every request was sent and p99 dispatch lag is within
`--max-dispatch-lag-s` (0.05 s by default), `lagged` when lag went over it,
and `incomplete` when Ctrl-C stopped the run early. The exit code is 0 when
faithful, 2 when lagged or incomplete, and 1 on errors or when every request
failed.

Multi-turn runs also record `tokens.cached_by_turn`: the cached prompt tokens
the server reported for each turn index, where turn 0 is each session's first
request, and their share of the prompt tokens. A turn whose responses carry no
`prompt_tokens_details.cached_tokens` is `unavailable` with null values, not
zero, because a server that does not report cached tokens has not reported a
miss. A turn where only some responses report it is `partial`. The summary
prints the first eight turns.

Two flags make a replay behave more like agent traffic:

- `--session-header NAME` sends the header `NAME: <run-id>-s<session>` on
  every request of a session, so a router that pins a session to one replica
  can do so. It needs a multi-turn format, and `--run-id` must then be
  printable ASCII short enough for the value to fit in 256 characters. The
  header name is recorded; its values are not.
- `--cache-salt` sends vLLM's `cache_salt` request field with a value drawn
  at random for each run, so the run cannot reuse prefix cache left by other
  tenants or earlier runs. The value is held in memory only and is redacted
  from any error the server echoes; the result records only that a salt was
  sent. Servers that do not know the field may reject the request.

`replay lint-prefix` checks whether a recorded agent kept its prompt prefix
stable from turn to turn, which is what lets a prefix cache hit. It reads
`otel-genai` traces whose spans captured message content
(`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true` in most
instrumentations). Within each session, keyed by `gen_ai.conversation.id`
or else by `traceId`, it compares every call with the one before it and
reports the first place the earlier call is not a prefix of the later one:
changed system instructions, changed or reordered tool definitions, or a
message that was changed, dropped or inserted. Each break is classified by
what changed at that point: a timestamp, a UUID, a hex id, a random-looking
id, or something else.

```bash
uv run llmtracefx-optimizer replay lint-prefix agent.otlp.jsonl --format otel-genai
```

The report holds counts, kinds, causes and positions only; no prompt text,
tool definitions or raw ids. `--json` prints it as JSON. The exit code is 0
when no avoidable break was found, 2 when a break was caused by a timestamp,
an id or reordered tools, and 1 on errors or when no call pair carried
content to compare. Other breaks, such as summarizing earlier turns, are
reported but do not fail the check, since they can be deliberate.
