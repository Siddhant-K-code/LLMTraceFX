# Cross-system comparison

`tune` compares configurations within one model and hardware target. `compare`
works across already-collected local and hosted systems. It is offline: it
loads no model, calls no API, deploys nothing, and runs no benchmark.

The command accepts only result directories shaped by `workloads run` or
`workloads run-api`: each row must have `verification.json` and the referenced
`final_record.json`. API rows also validate the collector's
`api_evidence.json` and completion marker. Flat `collect-api` output is not
accepted because it has no workload verification or quality result.

Use separate result directories for repetitions. Reusing one directory resumes
the completed row instead of measuring it again. Pass every repetition to
`--results`; duplicate paths count once.

```bash
uv run llmtracefx-optimizer compare \
  --results \
    artifacts/local/rep-1 artifacts/local/rep-2 \
    artifacts/frontier-api/rep-1 artifacts/frontier-api/rep-2 \
    artifacts/flash-api/rep-1 artifacts/flash-api/rep-2 \
  --policy examples/optimizer/compare-policy-local-vs-api-latency.json \
  --output artifacts/cross-system-compare.json \
  --explain

uv run llmtracefx-optimizer compare-report \
  --input artifacts/cross-system-compare.json \
  --output artifacts/cross-system-compare.html
```

Systems are compared only within a comparable stratum: identical workload and
version, prompt hash, context tier, evaluator, output cap, sampling, and request
shape. Different or unknown settings remain separate. System identity retains
model and revision, provider, runtime and backend, accelerator, quantization,
reasoning settings, endpoint route, decode mode, and collection configuration.

The collection configuration is `command.config_hash` in each `record.json`.
The `collect-mlx`, `native-mtp collect`, `collect-ollama` and `collect-api`
collectors also write the exact settings they hash as `command.config`,
including defaults that never appear in `argv`, so a reader can name the
setting two differing hashes disagree on. Records written before this carry
only the hash.

The report can carry pass rate, quality, total latency, client or local
first-token timing, correct cases per minute, provider-reported usage, and
estimated cost metrics where those values exist. It does not:

- rank local prefill timing against hosted client-observed time to first visible
  content;
- invent hosted peak memory or replace missing evidence with zero;
- combine objectives into a blended score;
- choose a winner when the evidence is tied, within noise, or limited to one
  system.

A hosted run whose stream tripped a timing rule (`reasoning-in-content` or
`buffered-stream`, see [Stream conformance](measure.md#stream-conformance)) keeps its
other metrics, but its time to first content is left out and the reason is
listed under the system's missing evidence.

Cost objectives require `--pricing` with a versioned manifest. No rates are
built in or fetched. Every monetary result is estimated from provider-reported
usage and the supplied rate entry. The file
`examples/optimizer/pricing-manifest-illustrative.json` contains invented
demonstration values and must not be used as a current price list.

`compare-report` renders a deterministic, self-contained HTML file. Paths and
endpoint hosts are redacted by default; `--include-paths` is explicit opt-in.
Prompt text, response text, reasoning content, and credentials are not fields
in the comparison schema.

See the synthetic, non-benchmark
`examples/optimizer/compare-report-example.json` and the example policies
`compare-policy-local-vs-api-latency.json` and
`compare-policy-cost-per-correct-case.json`.

## Paired A/B

`compare-ab` answers a narrower question than `compare`: two sets of runs, A
and B, were meant to differ only in the settings you name. Did they, and did
the change move pass rate, total latency or time to first token?

```bash
uv run llmtracefx-optimizer compare-ab \
  --a artifacts/q4/rep-1 artifacts/q4/rep-2 \
  --b artifacts/q8/rep-1 artifacts/q8/rep-2 \
  --vary quantization \
  --accept-difference runtime_version \
  --output artifacts/q4-vs-q8.json
```

Runs pair on the task alone: workload id, version, prompt hash and context
tier. Everything else is checked, not keyed on. The pre-check compares every
recorded identity field, every leaf of `command.config` and every recorded
server-side engine setting across the sides and gives one of four results:

| Pre-check | Meaning | Exit |
|---|---|---|
| `clean` | Only `--vary` and `--accept-difference` settings differ, and each `--vary` setting differs in every pair | 0 |
| `unvaried` | A `--vary` setting is the same on both sides in some pair | 2 |
| `unverifiable` | A difference cannot be ruled out: a field is recorded on only some runs, the configuration hashes differ and some run has no `command.config` to show why, or engine settings were captured for some runs and not others | 2 |
| `confounded` | An undeclared setting differs between or within the sides | 2 |

Invalid input exits 1. Metric verdicts are `inconclusive` unless the
pre-check is `clean`, because a difference could come from the undeclared
setting. With no `--vary`, a `clean` result is an A/A drift check: nothing
recorded differs, so any verdict is run-to-run noise or unrecorded drift.

A name is either a recorded field (`model_id`, `model_revision`,
`tokenizer_revision`, `quantization`, `model_family`, `provider`, `endpoint`,
`reasoning_effort`, `thinking_type`, `runtime_name`, `runtime_version`,
`runtime_backend`, `runtime_git_revision`, `accelerator`, `os_name`,
`os_version`, `architecture`, `cpu_model`, `total_memory_gb`, `decode_mode`,
`speculative_method`, `speculative_depth`, `seed`, `max_output_tokens`,
`temperature`, `top_p`, `request_shape`, `quality_metric`) or
`config.<path>` into `command.config`, such as
`config.request_parameters.temperature` or `config.prefill_step_size`, or
`engine.<setting>` for a server-side engine setting (below). A config path
that records a named setting belongs to it, so declaring either declares
both. A key one side's payload lacks shows as `(absent)` and counts
as a difference. The per-request `provider_extensions.request_id` is ignored.
Runs collected before `command.config` was recorded can only be checked by
their named fields; accept `execution_config_hash` to rely on those alone.

Each metric gets an exact two-sided sign test over pairs, at `--alpha`
(default 0.05) split evenly across the metrics that have data, plus the
logprob test when both sides recorded logprobs (see "Per-token logprobs"
below), two tests with `--speculative` (see "Speculative decoding"
below) and three with `--kv-cache` (see "KV cache" below). A pair counts
once however many runs it has, and each side contributes the same number of
runs to it (extra runs are dropped in a fixed order and counted in the
report). The output states the fewest pairs that can reach significance;
with three metrics at 0.05 that is 7. Pass rate reports the mean difference
B minus A, with a paired Newcombe interval when every pair has one run per
side. Latency and time to first token report the median B/A ratio, below 1
when B is faster, with a distribution-free interval.

Limits:

- A collector failure the record describes counts as a pass-rate fail.
  Latency and time to first token use only runs without an error, so a side
  that fails its slow requests looks faster than it is. Read them together
  with pass rate.
- Local prefill and hosted time to first content are different quantities.
  When the sides mix them, time to first token is not measured.
- Only recorded settings are checked. A server-side setting that neither
  the engine probe nor `--engine-config` records is invisible here.

### Server-side engine settings

`command.config` holds what the client sent. How the server was launched
(KV block size, prefix caching, chunked prefill, KV cache dtype, memory
fraction, parallelism) never appears in a request, yet it moves latency as
much as any request setting. `workloads run-api` can record it in each row's
`final_record.json`, under `engine`:

```bash
uv run llmtracefx-optimizer workloads run-api \
  --matrix output/matrix/manifest.json \
  --output-dir output/a \
  --provider local-vllm \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model-id my-model \
  --api-key-env VLLM_API_KEY \
  --engine-probe vllm \
  --engine-config engine.json
```

- `--engine-probe vllm` reads the `vllm:cache_config_info` metric from
  `/metrics` beside the endpoint (block size, cache dtype, prefix caching,
  GPU memory utilization, CPU offload, swap space, sliding window and the
  other `CacheConfig` choices) and the version from `/version`. vLLM drops
  the metric when launched with `--disable-log-stats`. It does not publish
  tensor parallelism or chunked prefill there; declare those.
- `--engine-probe sglang` reads `/server_info`, or `/get_server_info` on
  older releases, and keeps an allowlist of its server arguments:
  scheduling and memory, parallelism, dtype and quantization, attention and
  sampling backends, CUDA graphs, speculative decoding, LoRA and version.
  Model and draft paths keep only their last component.
- `--engine-config FILE` declares settings yourself, for any engine or for
  a setting the probe does not read. It is a JSON object; nested objects
  become dotted keys, so `{"scheduler": {"policy": "fcfs"}}` records
  `scheduler.policy`. Values are strings, numbers, booleans, null or lists
  of them. Keys that name a credential, and values holding the API key or a
  bearer token, are refused. With a probe, a declared value that disagrees
  with the probed one fails that row's capture.

Only an allowlist is kept, so launch commands, paths and keys an engine
reports never reach a record. Values the engine works out at startup, such
as how many KV blocks fit, go under `engine.observed` and are never
compared. The probe sends GET requests with the run's credential to the
endpoint's origin just before each row's request, so every record carries
the settings its request was served under. If the first of those fails,
the run exits 1 before sending any request. A later failure is written to
that row's `engine.error` and the row still runs. Rows that resume or are
unsupported send nothing, so they are never probed.

Engine settings are not part of the configuration hash. A resumed row keeps
the capture it was collected with, so adding `--engine-probe` to a finished
run records nothing until you rerun it with `--no-resume`. Behind a load
balancer the probe can reach a different replica than the request did;
probe one replica directly, or declare the settings when replicas could
differ.

`compare-ab` reads each setting as `engine.<setting>`:

- An undeclared setting that differs confounds the result. Name it with
  `--vary engine.block_size`, or `--vary engine` for every engine setting;
  a prefix such as `engine.scheduler` names every setting under it.
- A setting recorded by some captured runs and missing from others makes
  the result `unverifiable`, for example when the sides probed different
  engines. Accept the settings that do not matter.
- Once any run has a capture, a pair with a run that was not probed, or
  whose capture failed, makes the result `unverifiable`: that run could
  have been served differently. `--accept-difference engine_capture`
  relies on the runs that were captured.
- When no run has a capture, the result is unchanged and the report notes
  that server settings were not checked.

Engine settings stand apart from the named fields: declaring `quantization`
does not declare `engine.quantization`, and each is checked on its own.

### Per-token logprobs

`workloads run-api --top-logprobs K` asks the server for each generated
token's log probability and its top K alternatives (1 to 20) and records
them in each row's `api_evidence.json`, under `logprobs`. They are the
input for comparing two sides token by token, such as a quantized model
against its full-precision reference; `compare-ab` compares them (below).

- The flag is part of the request and its hash, so rows collected without
  it are sent again rather than resumed.
- A missing or malformed block never fails a row. It is recorded as
  `logprobs.error` with no positions.
- Positions that stream with reasoning deltas are counted as
  `reasoning_positions_skipped` and never recorded, because their tokens
  spell the reasoning text. Positions on a chunk with no text, which SGLang
  sends when a parser holds text back, go with the next chunk that has text,
  or with the last one at the end of the stream.
- The section ends with an error, rather than record positions out of line
  with the answer, when a chunk mixes reasoning and answer text, or when an
  answer chunk without positions follows a reasoning chunk with some. SGLang
  puts all of a decode step's positions on its first chunk, so the answer's
  first tokens can arrive with the end of the reasoning.
- Values are clamped to [-9999, 0], the floor vLLM uses for `-inf`. At most
  8192 positions or 16 MiB of token text are kept; `positions_seen` counts
  the rest.
- If the tokens spell the API key, or a cut or capped section ends partway
  into it, every position is withheld.
- vLLM reports logprobs before temperature and penalties are applied unless
  launched with `--logprobs-mode processed_logprobs`. Launch both sides the
  same way.

When both sides recorded logprobs, `compare-ab` compares them. Two answers
condition on the same text up to and including their first differing token,
so those positions are compared and nothing after them is. For each pair of
runs (A's first against B's first, and so on) it reports:

- top-1 agreement: how often both sides rank the same token first;
- a lower bound on the KL divergence per token from A to B, over the tokens
  both sides reported plus one bucket for everything else. Merging tokens
  can only lower KL, so the divergence of the reported distributions is at
  least this. `shared_mass` is how much of A's probability the shared
  tokens cover;
- first divergence at 16, 64 and 256 tokens: whether the answers were still
  the same that far in (`survived`), had split (`diverged`), or stopped
  being observed first (`censored`, such as at a length cap).

Two runs of one system differ too, so these numbers alone cannot say B is
different. The noise-floor test asks, unit by unit, whether B's second run
sits further from A's first run than A's second run does, over the
positions both comparisons share and can both score. Taking the second run on each side keeps
both in the same place in their side's sequence. It needs two runs of each
unit per side, such as two results directories per side as in the example
above. An exact two-sided sign test over the units gives:

| Verdict | Meaning |
|---|---|
| `departs` | B is further from A's first run than A's repeat is, in significantly more units |
| `b_closer` | A's repeat is further, in significantly more units. The runs are not interchangeable, so check how each side was collected |
| `no_departure_detected` | Neither direction is significant. This does not show the distributions match |
| `no_noise_floor` | No unit has two usable runs on each side; the figures are descriptive only |
| `unsupported` | No unit has a usable run on both sides |
| `inconclusive` | The pre-check is not `clean` |

The test joins the `--alpha` split when both sides asked for logprobs on
some paired run, whatever came back, so the split is fixed before anything
is compared. Its verdict never changes the exit code. With no logprobs on
either side, the report's `logprobs` is `null`.

A run is not compared when its section records an error, when it produced
hidden reasoning (its answer conditions on text that was never recorded),
when its tokens do not spell its `response.txt` from the start, or when its
artifact set changed after it loaded. The report counts each case per side.
Positions after the text runs out, such as an end token, are not compared.
A run ends naturally only when its text was used up, the server said
`stop` and no position went unrecorded; otherwise the rest of the answer is
treated as unobserved.

Limits:

- Tokens are matched by their text. The pre-check is what shows both sides
  serve the same model, and so the same tokenizer. Tokens that render to
  the same text cannot be told apart.
- Sides that asked for different K are compared at the smaller one.
- The bound is on the reported numbers. Engines that report logprobs before
  or after temperature, or round them, differ for that reason alone. The
  pre-check catches it when the setting that causes it is recorded.
- `departs` means the token probabilities differ, not that B answers worse.
  Read it with pass rate.
- Sampled decoding makes answers split sooner, so fewer positions are
  compared. Compare at temperature 0 to see further.

### Speculative decoding

`compare-ab --speculative` asks whether a change in draft acceptance bought
a faster decode. The two can part ways: a deeper draft accepts more tokens
per step but costs more to verify, and a larger draft model accepts more but
drafts slower. Both are tested on the same runs:

- time per output token (`tpot`): the decode time over N - 1 output tokens,
  as a median B/A ratio with the same sign test as the other metrics. Below
  1 means B decodes faster per token;
- the draft acceptance rate: accepted over drafted tokens, pooled per unit
  and side, as the median B minus A difference with a sign test.

The decode time is:

- for `workloads run-api`, the client-observed span from the first
  generated event to the last (`statistics.generation_window_ms`). It is
  used only when the collector also wrote
  `provider_completion_tokens_per_second`, which it does only when the
  window spans every counted token, reasoning included, and never when the
  stream tripped a timing rule. A stream that sends several tokens in its
  first event makes the value coarse; both sides of a pair share that, so
  the ratio still compares them;
- for `collect-mlx`, `timing.decode`, from the first token to the end.

Sides that mix the two get no `tpot` verdict. Draft counts come from the
server's own report (`server_reported.normalized.draft_tokens` and
`accepted_draft_tokens`, from vLLM or SGLang; see
[Server-side view of the same request](measure.md#server-side-view-of-the-same-request))
or, for local runs, `speculative.proposed_tokens` and
`accepted_tokens`. mlx-lm records how many draft tokens it accepted but not
how many it drafted, so its acceptance rate cannot be computed and the
report says so.

Both tests use one set of runs. When some unit has runs with a decode time
and usable counters on both sides, only such runs are used (`joint`), so an
acceptance change is never set against a speed change measured on other
runs. Otherwise the test whose evidence some unit has on both sides runs
alone (`tpot_only` or `acceptance_only`), and with neither nothing is tested
(`none`). Each side contributes the same number of runs per unit, as for
the other metrics.

The flag (`speculative.flag`) combines the two. X is the side whose
acceptance rate is significantly higher (`speculative.flag_side`):

| Flag | Meaning |
|---|---|
| `speedup` | X accepts more and decodes faster per token |
| `acceptance_with_slowdown` | X accepts more but decodes slower per token |
| `acceptance_without_speedup` | X accepts more, `tpot` shows no difference, and its interval rules out a per-token speedup for X of `--min-speedup` (default 0.05) or more |
| `speedup_not_established` | X accepts more, and a speedup of that size is neither shown nor ruled out. More units would settle it |
| `no_acceptance_difference` | Neither side accepts significantly more |
| `acceptance_unknown` | Acceptance cannot be compared, for example because only one side recorded counters. The `tpot` verdict still says which side decodes faster |
| `inconclusive` | The pre-check is not `clean` |

`--speculative` adds both tests to the `--alpha` split whether or not the
runs carry the evidence, so the split is fixed before anything is compared.
With three metrics at 0.05, each of the five tests gets 0.01 and a verdict
needs at least 8 pairs. The flag never changes the exit code. Without
`--speculative` the report's `speculative` is `null`, and its `notes` say
when the paired runs show speculative decoding.

For each side the report also describes every paired run, tested or not:
how many show speculation on, off or unknown, why decode times or counters
could not be used, the pooled acceptance rate, the accepted share (accepted
draft tokens over all output tokens, so how much of the answer the draft
wrote) and the median time per output token.

Limits:

- Time per output token leaves out time to first token, so a change that
  slows prefill and speeds decode shows only the second half here. Read it
  with total latency and time to first token.
- A hosted window is client-observed, so it includes network delivery
  between events.
- Acceptance rate and accepted share answer different questions. A deeper
  draft can raise the share while lowering the rate.

### KV cache

`compare-ab --kv-cache` asks whether a change moved the first run of a
prompt, the runs after it, or both. A prefix cache makes the second request
for a prompt cheaper than the first, so a unit that ran several times per
side mixes two populations. Pooling them hides a change that leaves the
first run alone and speeds every later one, such as a larger cache or a
host memory tier.

Each unit's runs on a side are ordered by their recorded start time. The
earliest is the first sight; the rest are repeats. Three tests follow:

- `first_ttft`: time to first token on the first sight, as a median B/A
  ratio with the same sign test as the other metrics;
- `repeat_ttft`: the same on the repeats. Repeats are matched by position
  before any run is filtered. With three runs of a unit on A and two on B,
  only the second run on each side is compared and A's third counts as
  dropped to balance. A later run never stands in for a failed one;
- `repeat_reuse`: the share of the prompt the server reported as cached
  (`cached_prompt_tokens` over `prompt_tokens`), pooled over the matched
  repeats of each unit and side, as the median B minus A difference.

| `repeat_reuse` verdict | Meaning |
|---|---|
| `a_higher`, `b_higher` | That side's repeats reuse a significantly larger share of the prompt |
| `no_difference_detected` | Neither direction is significant |
| `unsupported` | No unit has a repeat with both counts on both sides; `runs_not_usable` says why, per side |
| `inconclusive` | The pre-check is not `clean` |

The reuse sign test keeps tied units. Two sides often reuse exactly the
same share, and dropping those ties would test a different question: 8
units up and 24 unchanged have a median difference of zero, yet 8 of 8 is
significant on its own.

Only the start time orders runs. The run id and the results directory never
break a tie, since neither says which request reached the server first. A
unit is left out of all three tests, and named in `notes`, when a start or
end time on either side has no time zone or cannot be read, when two of its
runs started at the same instant, or when one started before another ended.
A failed run keeps its place: it may still have shown the server the
prompt, so the run after it is a repeat.

`--kv-cache` adds the three tests to the `--alpha` split whether or not the
runs carry the evidence, so the split is fixed before anything is compared.
With three metrics at 0.05, each of the six tests gets 0.05/6 and a verdict
needs at least 8 pairs; with `--speculative` as well, 9. The verdicts never
change the exit code. Without `--kv-cache` the report's `kv_cache` is
`null`, and its `notes` say when some unit ran more than once and reported
cached tokens.

For each side the report also describes the first-sight and repeat runs:
how many failed, the median time to first token, the pooled cached share,
and the median over units of repeat over first-sight time to first token.
SGLang with HiCache reports where cached tokens came from
(`cached_tokens_details`); the report sums them over the repeats by tier
(`device`, `host`, `storage`) and names the storage backend.

First sight is not the same as a cold cache. Nothing recorded shows the
cache was empty, so the strata are named for the order the runs came in.
To make the first sight cold:

1. Reset the cache before each side: restart the server, or call
   `POST /flush_cache` on SGLang or `POST /reset_prefix_cache` on vLLM
   (started with `VLLM_SERVER_DEV_MODE=1`).
2. Run each side as one block, A then B, one request at a time. The report
   notes every endpoint where A's runs and B's runs overlap in time, since
   one side may have warmed the cache for the other.

Limits:

- Units that share a cache are not independent. A common system prompt
  cached by one unit speeds the next. Read p-values as conditional on the
  workload and the order it ran in.
- Hosted APIs report cached tokens on their own terms. A provider that
  caches only long prefixes reports zero for short prompts on both sides.
- A unit that ran once per side has a first sight and no repeats, so
  `repeat_ttft` and `repeat_reuse` need two or more runs of each unit per
  side.
