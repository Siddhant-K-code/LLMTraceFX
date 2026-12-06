# Ecosystem gap analysis

This note compares LLMTraceFX with the wider inference benchmarking and
observability ecosystem. It covers what users of neighbouring tools expect,
what LLMTraceFX already does that they do not, and which channels would make
the project easier to find. It then describes the features this analysis
led to, from `server-metrics` and `export` to `sweep-api` and `replay`.

Every follow-up from that first survey has been built. A second survey on
2026-11-19 checked what changed upstream since then and what LLMTraceFX now
lacks. Its findings and a new prioritized follow-up list are in
[November 2026 refresh](#november-2026-refresh) at the end.

The survey was carried out in late 2026 against upstream source where
possible. Metric names for vLLM, SGLang and llama.cpp were checked against
current source (`vllm/v1/metrics/loggers.py`,
`python/sglang/srt/observability/metrics_collector.py`, and the llama.cpp
server README). TGI names come from its Rust source as summarised by the
research pass and are less thoroughly verified.

## Tools compared

| Tool | Load model | Server-side signals | Goodput or SLO | Energy | Correctness | Provenance |
|---|---|---|---|---|---|---|
| `vllm bench serve` | rate, Poisson or gamma, concurrency, ramp | partial (`/metrics` for spec decode) | yes | no | no | CLI echoed in JSON |
| SGLang `bench_serving` | as vLLM, plus Mooncake replay | `--cache-report` | yes, rate and attainment | no | no | CLI echoed |
| NVIDIA AIPerf (GenAI-Perf successor) | concurrency, rate, trace replay, sweeps | `--server-metrics` Prometheus scrape, `--gpu-telemetry` | yes | GPU power via DCGM or NVML | partial | `run_info` with seed, sweep and trial |
| GuideLLM (vllm-project) | rate, concurrency, sweep, warmup windows | collector metrics from Prometheus | richest model (request and token goodput) | no | no | windowed exclusion |
| HF inference-benchmarker | sweep, open-loop rate, closed-loop VUs | no | no | no | no | config driven |
| Ray LLMPerf (archived Dec 2025) | fixed concurrency | no | no | no | separate correctness script | none |
| `llama-bench` | single stream | no | no | no | no | repetitions |
| Ollama response timings | none (per request fields) | no `/metrics` endpoint | no | no | no | none |
| mlx-lm server benchmark | concurrency | no | no | no | no | none |
| MLPerf Inference | formal scenarios | n/a | latency caps | MLPerf Power | mandatory accuracy | audited |
| LLMTraceFX | single request; **now: concurrency and rate sweeps** (`sweep-api`) | **now: `server-metrics`** | **now: request and token goodput** (`sweep-api`) | Apple Instruments, **now: NVML (`gpu-energy`)** | every workload verified | per value provenance |

## Gaps, ranked by how strongly users expect them

1. **Concurrency and request rate sweeps.** Table stakes for every serving
   benchmark. LLMTraceFX measures one request at a time by design. A sweep
   mode would need its own attribution story because per request timings
   stop being isolated. **Built in this branch as `sweep-api`.**
2. **Goodput and SLO attainment.** vLLM, SGLang, GuideLLM and AIPerf report
   the fraction of requests or tokens that meet joint TTFT, TPOT and E2E
   targets. This depends on item 1. **Built in this branch as part of
   `sweep-api`.**
3. **Server-side metrics during a run.** GuideLLM and AIPerf scrape the
   server's Prometheus endpoint so users can tell "the client saw slow TTFT"
   apart from "the server queue was the bottleneck". **Built in this branch
   as `server-metrics`.**
4. **Native vLLM, SGLang, TGI and Ollama collectors.** Partly addressed by
   item 3, which reads the server's own histograms instead of inferring
   phases at the client. **Ollama is built as `collect-ollama` and
   `sweep-ollama`.**
5. **GPU telemetry and energy (NVML or DCGM).** LLMTraceFX covers Apple
   silicon through Instruments. **Built in this branch as `gpu-energy`, for
   NVIDIA power and energy through NVML, with dcgm-exporter as a second
   source.**
6. **Trace replay (Mooncake, ShareGPT timed replay, BurstGPT).** SGLang,
   AIPerf and AISBench all added Mooncake replay within the last year.
   **Built in this branch as `replay`.**
7. **Prefix cache hit rate under load.** `server-metrics` now reports the
   vLLM `prefix_cache_queries` and `prefix_cache_hits` counter deltas, and
   SGLang's `cached_tokens_total`, for the measured window.
8. **Export to observability backends.** Datadog, Honeycomb, Langfuse,
   Grafana (through OpenLIT), MLflow and W&B Weave ingest OTLP spans that use
   the OpenTelemetry GenAI semantic conventions. Perfetto is the common
   viewer for timelines. **Built in this branch as `export otlp`,
   `export otlp-metrics` and `export perfetto`.**
9. **Reasoning aware first token timing.** AIPerf separates time to first
   token from time to first output. The OTLP export follows the GenAI
   convention for `gen_ai.response.time_to_first_chunk`, which counts
   reasoning chunks, and keeps the first visible content offset as a
   separate attribute.
10. **Scheduling fidelity diagnostics.** GuideLLM reports dispatch and
    scheduling delay so users can trust the load generator itself. Only
    relevant once item 1 exists. **Built in this branch as part of
    `sweep-api`.**

Importers for `vllm bench serve --save-result` JSON, AIPerf
`profile_export_aiperf.json`, GuideLLM `benchmarks.json`, SGLang
`bench_serving` JSONL, `trtllm-bench --report_json` and `llama-bench -o json`
or `-o jsonl` let users bring existing results into LLMTraceFX without
rerunning. The first five formats carry percentile fields (`p99_ttft_ms`, per
metric `avg`, `p50`, `p99`, or `percentiles.p99`), and llama-bench carries the
mean and standard deviation over repetitions. These are statistics another tool computed, so they feed
the perf gate rather than `compare`, and they carry their own provenance
labels. See "`import vllm-bench`, `import aiperf` and `import guidellm`"
below, and `import sglang-bench`, `import trtllm-bench` and
`import llama-bench` after it.

## What LLMTraceFX already does that others do not

- **Provenance on every value.** AIPerf classifies metric types, and
  GenAI-Perf splits raw and derived files, but no surveyed tool labels each
  number with how it was obtained.
- **Refusal as an outcome.** Other tools print a number. LLMTraceFX returns
  `inconclusive` or `unsupported` when the evidence does not support one.
  `server-metrics diff` follows this: a window that other traffic touched is
  reported as contaminated and its highlights are withheld.
- **Single objective `tune` without composite scores.**
- **Verified deterministic workloads.** Correctness is checked on the same
  request that was timed.
- **Local and hosted runs in one `compare`.** Most tools are either local
  only or server only.
- **Apple Instruments Metal intervals and the KV cache truth auditor.**
- **Offline, self-contained HTML reports.**

## Adoption and discoverability

Ranked by expected return for effort:

Items 1 to 5 are now done; see below.

1. **Publish a perf gate GitHub Action** that runs a pinned workload, compares
   against a committed baseline and fails a pull request on regression. A
   similar action (`waynehacking8/inference-perf-gate`) shows demand but has
   no provenance model.
2. **Submit to `tensorchord/Awesome-LLMOps`** (observability and performance
   sections) and **`rafska/Awesome-local-LLM`** (benchmarks section). Both
   have light PR processes.
3. **Submit to an `awesome-mlx` list** (`antranapp/awesome-mlx` already lists
   `mlx-bench`).
4. **Add PyPI and CI status badges** to the README header, as GuideLLM does.
5. **Host a small Hugging Face Space** that renders published evidence. The
   LLM-Perf leaderboard shows this is the strongest distribution channel for
   a measurement tool.
6. **OTLP export makes LLMTraceFX visible inside tools people already run.**
   A run exported with `export otlp` can be loaded by an OpenTelemetry
   Collector (`otlp_json_file` receiver) and forwarded to Datadog, Honeycomb,
   Langfuse or Grafana Tempo.
7. The OpenTelemetry ecosystem registry is frozen
   (open-telemetry/opentelemetry.io#11377). Track it rather than submitting.
8. LLMPerf and its leaderboard were archived in Dec 2025 and Jan 2026. Its
   former users need a home for correctness-checked performance testing,
   which LLMTraceFX already offers.

## Features built from this analysis

### `server-metrics`

`server-metrics snapshot` saves one scrape of a server's Prometheus endpoint.
`server-metrics diff` compares two snapshots taken around a measured request
and writes server-side evidence: counter deltas, histogram count, sum and
bucket deltas, and gauge values. Server histograms are labelled
`measured_native`, the same provenance the llama.cpp parser gives the
runtime's own timers. Bucket-bound quantiles are `estimated`, and means are
`derived`.

A scrape is server wide. Every delta counts all traffic in the window, not
only the measured request. The diff therefore checks the server's own
request counter against the expected request count and reports one of
`attributed`, `contaminated`, `incomplete`, `counter_reset`, `unverifiable`
or `operator_asserted`. Only `attributed` and `operator_asserted` windows
produce highlights. llama.cpp exposes no request counter, so its windows are
`unverifiable` unless the operator asserts isolation.

`collect-api --server-metrics-url` takes the two snapshots automatically
around a single request. It re-scrapes for up to
`--server-metrics-settle-timeout` seconds while the server has not yet counted
the request, and it deletes any `server_metrics_evidence.json` left by an
earlier run in the same directory. `export` also refuses server evidence whose
scrape window does not bracket the run.

An NVIDIA Dynamo frontend has its own profile. `--server-metrics-worker-url`
(or `server-metrics diff --worker-before --worker-after`) adds one worker's
`DYN_SYSTEM_PORT` scrape, diffed with the engine's profile and nested under
`worker` with its own attribution. The top-level attribution is the
frontend's alone. `export otlp-metrics` has no checked mapping for Dynamo
yet, so it notes the runtime and maps nothing.

### `export otlp` and `export perfetto`

`export otlp` turns a record, and optionally its API evidence and server
metrics evidence, into one OTLP/JSON `TracesData` line. The output follows the
file exporter format, so the OpenTelemetry Collector `otlp_json_file`
receiver can read it with `start_at: beginning` (see the
[full config](evidence.md#export-to-observability-tools)). Spans use the GenAI semantic conventions (`gen_ai.operation.name`,
`gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.usage.*`,
`gen_ai.response.time_to_first_chunk`). Every timing keeps its provenance as
`llmtracefx.*` attributes.

`export perfetto` writes the same spans as Chrome trace event JSON for
ui.perfetto.dev or `chrome://tracing`.

API runs use real client offsets for their child spans. Local runs only
record phase durations, so their phases are laid out back to back and marked
`llmtracefx.span.placement=sequential_from_durations`. That layout is an
assumption, not a measurement.

### `export perfetto-proto`

`export perfetto-proto` writes a native Perfetto protobuf trace (`Trace` of
`TracePacket`s carrying `TrackEvent`s), for one record or for a whole
`sweep.json`. Chrome JSON `X` slices must nest, so overlapping requests and
power cannot share one view there; the protobuf format has named tracks,
counter tracks and flows.

- One run: the spans nest on "spans" lanes, the SSE events are instants, the
  cumulative output characters are a `UNIT_COUNT` counter (the same values as
  the JSON `C` events), and each GPU in `--gpu-energy` gets a power counter in
  watts.
- A sweep: one slice per point, one slice per request on same-named sibling
  lanes so overlapping requests stack, a flow from each request's
  `scheduled_offset_s` to its dispatch, a first token instant, a derived
  requests in flight counter, and the power counters. Request times are the
  point's `load_context.started_at_utc` plus the row offsets.

NVML samples (`offset_ms`, `power_mw`) and dcgm-exporter samples
(`scrape_end_offset_ms`, `power_w`) are both read, but only when the evidence
window holds the whole run or sweep; the alignment assumption is written into
each power track's description. Timestamps are nanoseconds
on `BOOTTIME`, and a `ClockSnapshot` maps 0 to the earliest wall clock time. Track
UUIDs and flow IDs are hashed from the run ID or sweep start, so the output is
deterministic.

The wire encoder is a few small pure Python functions, so no dependency is
added. The `perfetto` package's `trace_builder` needs `protobuf` at run time,
which is not worth a required dependency for one exporter. Field numbers were checked
against google/perfetto `1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d` (v59.1):
[`trace.proto`](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/protos/perfetto/trace/trace.proto),
[`trace_packet.proto`](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/protos/perfetto/trace/trace_packet.proto),
[`clock_snapshot.proto`](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/protos/perfetto/trace/clock_snapshot.proto),
[`track_event.proto`](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/protos/perfetto/trace/track_event/track_event.proto),
[`track_descriptor.proto`](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/protos/perfetto/trace/track_event/track_descriptor.proto),
[`counter_descriptor.proto`](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/protos/perfetto/trace/track_event/counter_descriptor.proto) and
[`debug_annotation.proto`](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/protos/perfetto/trace/track_event/debug_annotation.proto). Flows use
`flow_ids` (47) and `terminating_flow_ids` (48), not the deprecated 36 and 42.
The output was also parsed with that release's `perfetto_trace_pb2` and loaded
in `trace_processor` v59.1 with no import errors. `export perfetto` is
unchanged and stays as the fallback.

### `export otlp-metrics`

`export otlp-metrics` aggregates API runs into one OTLP/JSON `MetricsData`
line in the same file exporter format. Names, units, bucket boundaries and
attributes follow the GenAI metrics in
`open-telemetry/semantic-conventions-genai` at commit `76e0c19`, where the
GenAI conventions now live. It records the client inference metrics
(`gen_ai.client.inference.duration`, `.time_to_first_chunk`,
`.time_per_output_chunk`, `.operation.input_tokens` and `.output_tokens`) and
the server metrics (`gen_ai.server.time_to_first_token`,
`.time_per_output_token` and `.request.duration`). The conventions say
`gen_ai.client.operation.duration` should not be reported for inference, and
`gen_ai.client.token.usage` has been replaced, so neither is emitted.

Each point adds `llmtracefx.provenance` and `llmtracefx.source`, so values
measured in different ways never share a histogram, and each run is an
exemplar that points at its `export otlp` root span. Failed runs keep their
duration and token points with `error.type`. Server values come only from an
attributable window that held exactly one request, from vLLM and SGLang
histograms whose definitions match the conventions, and for TGI only from the
end to end duration. These mappings were checked against vLLM `1ae1b64`,
SGLang `b6d4389` and TGI `b4adbf2`. TGI is archived upstream, so its
profile is legacy.

Where it departs from the conventions on purpose:

- Missing token usage is left out. The conventions ask for 0.
- vLLM's TPOT of 0 for a one-token reply is left out, since no time per token
  was measured.
- TGI's per-token mean divides by all generated tokens and includes prefill,
  so it is not reported as `gen_ai.server.time_per_output_token`.
- Local records are skipped. Their phases are not one inference call.
- The `gen_ai.client.inference.usage.*` counters are not emitted. They are
  sums, not histograms, and the records do not say which modality the tokens
  were, so every value would be `unknown`.

The output was checked with OpenTelemetry Collector contrib 0.165.0: the
`otlp_json_file` receiver (`start_at: beginning`) parsed it with no errors,
the `prometheus` exporter produced the expected `_bucket`, `_sum` and
`_count` series, and the `file` exporter wrote it back unchanged apart from
the receiver's own file name metadata.

### `gate` and the perf gate Action

`gate` compares candidate records with baseline records and exits 0 (pass),
1 (regression) or 2 (inconclusive). Both groups must share the model,
quantization, runtime name and backend, platform, workload hash and token
counts. The runtime version and config hash may differ, because those are
usually what the pull request changes. The metric's unit and provenance must
match on both sides. A regression is reported only when the relative change
exceeds `--max-regression` and the absolute difference exceeds the summed
population standard deviations of the two groups. Otherwise a worse result
is inconclusive and the report asks for more runs. `decode_tokens_per_second`
is derived from `timing.decode` and the generated token count, and it is
labelled `derived_from_<provenance>`.

`action.yml` at the repository root wraps the command as a composite action.
The gate imports only the standard library, so the action installs nothing
beyond Python. It writes a Markdown table to the job summary and exposes
`verdict` and `report` outputs. The `perf gate action self-test` CI job runs
the action against committed fixtures and checks all three verdicts.

### `import vllm-bench`, `import aiperf` and `import guidellm`

`llmtracefx-optimizer import vllm-bench <file>` reads a
`vllm bench serve --save-result` JSON file, and
`llmtracefx-optimizer import aiperf <file>` reads an AIPerf
`profile_export_aiperf.json` (schema versions 1.0 to 1.7 and older files
without a version). Each writes an `llmtracefx.imported_benchmark` artifact.
The artifact records the source tool, its version when the file states one
(vLLM files do not), the source schema version, the source file name and the
sha256 of its bytes.

Every value keeps the key it came from. Statistics the tool computed (means,
medians, percentiles, standard deviations, rates) are labelled
`imported_derived`. Counts and totals the tool reported are labelled
`imported_reported`. Neither is `derived`, which in LLMTraceFX means
LLMTraceFX computed the value, and neither is a measurement. Keys the importer
does not map are listed in `unmapped_keys`. Load settings it cannot find are
listed in `load_unresolved`. Nothing missing is filled in. For example, vLLM
writes only the percentiles passed to `--percentile-metrics`, so a file saved
with the default `99` has no p50.

The importers refuse a file rather than guess when it is not one JSON object
(`--append-result` files hold several), holds NaN or Infinity, has the wrong
type for a key, has no successful requests, is a pooling or embedding result,
or comes from the other tool. AIPerf files are also refused when the run was
cancelled or incomplete, used more than one model, counted more than one phase
toward results, or are a timeslice, aggregate or collated export. Endpoint
URLs, headers and API keys are never copied.

`llmtracefx-optimizer import guidellm <file> [--benchmark INDEX]` reads one
benchmark from a GuideLLM `benchmarks.json` report. Report version 1
(GuideLLM 0.5 and 0.6) and version 2 (0.7 and later, including 0.8.1) are
read; any other `metadata.version`, and reports from 0.4 or earlier that state
none, are refused. A report with several benchmarks (a sweep, or several rates
or stream counts) is refused unless `--benchmark` picks one, and the refusal
lists them. Each GuideLLM metric is a distribution split by request status;
only the `successful` part is read, and a zero filled placeholder for an
empty status is skipped. Latency metrics keep mean, median, `std_dev` as
`std`, min, max and the p0.1 to p99.9 percentiles. Rate metrics keep only the
mean, which is the count over the measurement window, because GuideLLM's
percentiles of a rate are instantaneous rates between events. GuideLLM weights
`time_per_output_token_ms` by output tokens and `inter_token_latency_ms` by
output tokens minus one, and counts a request with no value as 0; each metric
carries these as notes. `request_totals` gives completed, failed (errored) and
incomplete counts. The strategy fields, warmup and cooldown settings and each
constraint (as canonical JSON) form the load, so only runs with the same
settings compare. A sweep stores each limit as a list with a `current_index`;
the entry that applied is picked the way GuideLLM does, so a sweep benchmark
and a single run with the same limit match. The endpoint is the backend, API
route and streaming mode. Version 2 reports state them; version 1 reports
state only what the user passed, so GuideLLM's defaults
(`/v1/chat/completions`, streaming on) fill the rest. A setting that still
cannot be resolved marks the run unresolved and the gate refuses it. The
per-request `requests` lists are not read in this version: they hold prompt
and output text, and reading them the way `import aiperf --records` reads
AIPerf's records is a follow-up. Endpoint URLs and API keys are never copied.

`llmtracefx-optimizer import sglang-bench <file> [--benchmark INDEX]` reads one
run from the JSONL file `python -m sglang.benchmark.serving` (formerly
`sglang.bench_serving`) appends to, checked
against SGLang `b6d4389` (v0.5.23). Each line is one run
([result](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py#L1864-L1931), [append](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py#L1954-L1975)), so a file with several
lines is refused unless `--benchmark` picks one, and the refusal lists each
line's request rate, concurrency and tag. `request_rate` is written as a bare
`Infinity` for "send all at once"; that one key is read as `inf` and any other
non-finite value is refused. The model is `served_model_name`, or
`model_path`, from the saved `server_info`
([`/server_info`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/entrypoints/http_server.py#L901-L930));
a null `server_info`, which a non-SGLang server leaves, is refused, and for a
prefill/decode router the first decode worker is used. The launch command, API
key and other server settings are not copied. The load is the request rate,
max concurrency, dataset name, the ShareGPT and random length settings and the
goodput SLO targets. bench_serving writes no failed count; with
`--output-details` the `errors` list has one entry per request sent, so
`requests_sent` and `failed_requests` (entries minus completed, labelled
`derived`) come from its length, and without it both are unresolved and the
gate refuses the run. Mean, median, std and p90 to p99 of e2e latency, TTFT,
TPOT and ITL are copied ([`calculate_metrics`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py#L1136-L1313)). When the
run did not stream, SGLang writes zeros for ITL and TTFT is the whole
latency ([chat](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py#L506-L516)) or, for the `sglang` and OpenAI completions
backends, slightly more, because latency is read before the chunk is parsed
([`serving.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py#L756-L787)). TPOT is then 0 or slightly negative, so when
every ITL statistic is 0 the three are left out and the streaming mode is unresolved. Multi-turn
runs record 0 input tokens ([`serving.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py#L1676)); the input total and
input throughputs are then left out and the run is unresolved. Output tokens
are the server's `completion_tokens`, or the requested length when the
server reported none.

`llmtracefx-optimizer import trtllm-bench <file> [--concurrency N]` reads the
`--report_json` file `trtllm-bench throughput` or `latency` writes, checked
against TensorRT-LLM `e6ecd28`. The file is `get_statistics_dict` dumped as
JSON ([`reporting.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/dataclasses/reporting.py#L433-L645),
[write](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/__init__.py#L152-L160)) and holds one run. trtllm-bench
has already converted to ms and per second, so values are copied as written.
`streaming_metrics` (TTFT, TPOT and per-user generation speed) is written only
for streamed runs ([`reporting.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/dataclasses/reporting.py#L563-L601)),
so its presence is the streaming flag. The report does not record
`--concurrency`, `--duration`, `--beam_width` or sampler options. Concurrency
comes from `--concurrency` at import. Its default differs by subcommand:
-1, unlimited, for `throughput`
([`throughput.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/throughput.py#L249-L255)) and 1 for
`latency` ([`low_latency.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/low_latency.py#L171-L177)),
and the report does not say which subcommand ran. A declared value below the measured
`avg_num_concurrent_requests` is refused because requests are timed inside
the concurrency semaphore
([`asynchronous.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/utils/asynchronous.py#L105-L110)).
Without it, concurrency is unresolved and the gate refuses the run. Any task
error raises before a report is written
([`asynchronous.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/utils/asynchronous.py#L235-L246)), so
`failed_requests` is 0 and labelled `derived`. Token totals are
`avg_input_length` and `avg_output_length` times `num_requests`, also
`derived`, and refused when the product is not a whole number. Requests cut
by the `--duration` deadline are dropped from the report
([`throughput.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/throughput.py#L192-L198)), so a report with
fewer completed requests than `dataset.num_requests` has an unresolved
duration. The `latency` subcommand writes the same shape and cannot be told
apart from `throughput`. Engine dtype, quantization, parallel sizes, batch
limits and the GPU name are run metadata, not part of the gate key.

`llmtracefx-optimizer import llama-bench <file> [--benchmark INDEX]` reads
the file llama.cpp `llama-bench -o json` or `-o jsonl` writes, checked against
llama.cpp `f8caa5e` (b12535). `-o json` is one array of test objects and
`-o jsonl` one object per line, with the same keys
([`llama-bench.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L1802-L1851));
the closing `]` is written after the last test, so an interrupted `-o json`
run is refused as unterminated. A test is one combination of settings
repeated `-r` times on a single sequence
([`llama-bench.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L1326-L1475)),
and `--benchmark` picks one. Each repetition times `n_prompt` prompt tokens
then `n_gen` generated tokens. Warmup and the `n_depth` context fill run
before the timer starts
([`llama-bench.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L2434-L2534)).
`samples_ns` holds the time of each repetition in nanoseconds and
`samples_ts` the rate `1e9 * (n_prompt + n_gen) / ns`. `avg_ts` and
`stddev_ts` are the mean and the `n - 1` standard deviation of those rates,
and `avg_ns` is the integer mean of the times
([`llama-bench.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L102-L118),
[`L1563-L1577`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L1563-L1577)).
The importer recomputes all three from `samples_ns` and refuses a file where
they disagree, so a build that redefines them is not compared silently.
`tokens_per_second` (mean, and std from 2 repetitions) and
`repetition_time_ms` (`avg_ns` / 1e6) are `imported_derived`. `stddev_ns`
is skipped because it is computed in `uint64_t` and wraps for repetitions
longer than about 1.9 s at 5 repetitions. A failed prompt or generation
step exits before the test is written
([`llama-bench.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L2508-L2534)),
so `failed_requests` is 0 and labelled `derived`; repetitions are the
completed requests and the token totals are `n_prompt` and `n_gen` times
the repetition count. The load is `n_prompt`, `n_gen`, `n_depth` and the
repetition count. The model id is the GGUF file name without its directory
plus `model_type`. The llama.cpp build is the engine under test, so it is
run metadata with the thread, batch, offload, KV cache and flash attention
settings and the CPU and GPU names, and `gate` can compare two builds on the
same test. Warmup, `--numa`, `--prio` and `--delay` are not in the file and
are listed under `run.not_recorded`.

Imported artifacts go to `gate`, not `compare`. `compare` reads sealed
`workloads run` directories and only compares systems that ran the identical
workload: same prompt hashes, evaluator, output cap and sampling, with a
correctness result for every row. Neither export has per-prompt hashes or
correctness results, so an imported file cannot join a comparable unit, and a
unit of its own would compare nothing. Imports are not turned into
`ExperimentRecord`s either, because a record holds per-run phase measurements
and platform facts that these files do not have.

With imported artifacts a user can archive a provenance-tagged summary of an
existing run and gate a pull request on N baseline and N candidate runs of the
same tool, model, endpoint, load and token totals, for example
`--metric ttft_ms.p99`, `--metric time_to_first_token.p99` or
`--metric time_to_first_token_ms.p99`. Each imported
file counts as one run, and the same file cannot be counted twice. A run with
failed requests, an unstated failure count or unresolved load is excluded and
listed. Imports cannot be used with `compare`, `tune` or the lab, cannot be
mixed with LLMTraceFX records in one gate, and results from different tools
cannot be gated against each other, because the tools define their metrics
differently. No summary import holds per-request data or correctness results.

`import aiperf <summary> --records profile_export.jsonl` reads AIPerf's
per-request records (the `MetricRecordInfo` lines in
[`record_models.py`](https://github.com/ai-dynamo/aiperf/blob/ebcdc98ad69388b86564e25bc1a6976fc50051a7/src/aiperf/common/models/record_models.py),
unchanged in the fields read from AIPerf 0.2.0 to 0.14.0) and writes an
artifact with tool `aiperf-records`. LLMTraceFX computes the statistics:
nearest rank percentiles over successful profiling records with
distribution-free 95% intervals, throughput over the records' window, and,
with `--slo-ttft-ms`, `--slo-tpot-ms` or `--slo-e2e-ms`, goodput and the share
of requests that met every target. These values are labelled `derived`; each
percentile also states its sample count, whose per-request inputs are
`imported_reported`. The records hold no model, endpoint, load or version, so
the summary from the same run is required, goes through the summary checks,
and is recorded as the companion with its sha256. The import is refused when
the records and summary disagree on successful or failed requests or token
totals, when the records span more than one profiling phase or repeat an
`x_request_id`, when a used field has the wrong type or unit or a duplicate
key, and when goodput would need a value a record lacks. `gate` keeps
`aiperf-records` artifacts apart from summary imports, uses runs with failures
for goodput only, and compares goodput only across runs with the same targets
and number of requests sent (token totals leave failed requests out, so they
are not used for goodput).

### `gpu-energy`

`gpu-energy record` runs one command and reads NVIDIA power and energy
through NVML (the optional `nvml` extra). It reads each GPU's total energy
counter before and after the command and polls power while it runs. The
counter delta is `energy`, labelled `measured_native`. A trapezoid over the
power samples is `sampled_power_integral`, labelled `estimated`, and is never
called energy. A counter that went backwards, did not move or could not be
read leaves `energy` null with a reason. Too few samples, a failed read or a
full sample buffer does the same for the sampled values. Power comes from the
timestamped `NVML_FI_DEV_POWER_INSTANT` field and is integrated over driver
timestamps. A GPU that cannot give it falls back to `nvmlDeviceGetPowerUsage`
for the whole window, with the reason recorded.

NVML readings are device wide. On each poll the collector also lists the GPU
processes and walks their parent PIDs. A process outside the command, its
children and any `--gpu-pid` makes the window `contaminated`. A window that
cannot be checked (PID namespaces, MIG, a failed listing, or the command never
listed) is `unverifiable` unless the operator passes `--assume-isolated`.
Each poll also reads `nvmlDeviceGetProcessUtilization` since the last sample,
so a process that used the GPU between two lists is classified too, and the
samples are kept in the evidence.
Only attributable windows of a command that exited 0 produce highlights.
`gpu-energy capability` reports what the machine supports and exits 3 when
NVML is unavailable, including on macOS.

NVML is the default source. `--source dcgm-exporter` reads a running
dcgm-exporter instead (pinned against v4.9.0, `4e663a5`, and v4.8.4,
`fafd151`). Its scrapes carry no timestamp and it refreshes every 30 s by
default, so `record` brackets the run with the first counter change seen
before and after it and states the bracket. The energy delta is refused with
`bracket_too_wide` when the command is under 90 % of the widest span the
delta can cover. The collect interval is recorded with its basis (operator
stated, observed from counter changes, both, or the 30 s default), and the
bracket states the overhead it implies and the shortest command that would
pass. Power is listed per scrape but not integrated, and the
window is `unverifiable` because the exporter has no process list. The DCGM
Python bindings are not on PyPI and need `nv-hostengine`, and `dcgmi dmon`
prints no timestamps, so neither is used.

### `sweep-api`

`llmtracefx-optimizer sweep-api` runs one request mix at several
concurrency levels (closed loop) or request rates (open loop, Poisson or
constant arrivals) against an OpenAI-compatible endpoint, using the same
streaming client as `collect-api`. Each point reports nearest rank latency
percentiles for TTFT, first content, TPOT and E2E, throughput, and goodput.

Goodput is the share of dispatched requests that met every stated TTFT, TPOT
and E2E target. Failed requests stay in the denominator. A request whose value
for a stated target is missing is unverifiable: the headline fraction is then
withheld and lower and upper bounds are reported instead. Token goodput is
withheld when any request lacks a provider token count.

Requests in a sweep overlap, so a sweep is its own artifact kind,
`llmtracefx.load_sweep`, with an `attribution` block that lists what it can
and cannot claim. It writes no `record.json`, and `gate`, `compare` and the
single-request exports refuse sweep artifacts rather than mix them with
single-request records. Values keep the existing provenance labels.

Each point also carries scheduling diagnostics (dispatch lag, closed loop slot
refill, arrivals held by the in-flight cap, client CPU use) and is marked
degraded when the client could not keep to its schedule.
`--server-metrics-url` pairs each point with a Prometheus window. The load
generator is a separate module, `load/dispatcher.py`, that also supports
arrivals at given timestamps for trace replay. See
[load-sweeps.md](load-sweeps.md).

`sweep-llama-cpp` (llama.cpp's native `/completion`) and `sweep-mlx`
(in-process mlx-lm) reuse the same dispatcher and artifact. `sweep-mlx`
refuses more than one request in flight, and `sweep-llama-cpp` refuses more
than the server's slots unless told to queue. Each records its limit in the
attribution block.

### `replay`

`llmtracefx-optimizer replay validate|plan|run` reads Mooncake JSONL,
BurstGPT CSV and AIPerf `single_turn` JSONL. Field names follow the upstream
sources: the Mooncake `FAST25-release` traces, the BurstGPT README, and
AIPerf's `SingleTurn` model. There is no separate "ShareGPT timed" format
upstream; AIPerf `single_turn` with `timestamp` and `text` is how other tools
replay ShareGPT prompts at given times, so that is the format read here.

Parsing is strict. A row with a missing, extra or mistyped field, a timestamp
that goes backwards, or a Mooncake hash id that names two different block
lengths refuses the whole trace with its line number. Nothing is skipped or
repaired. BurstGPT rows with zero tokens are refused unless
`--exclude-failed` drops them and counts them by reason.

The schedule records the trace sha256, the window, the time scale and the
prompt salt. Mooncake prompts are built from `hash_ids`, so shared prefixes in
the trace are shared prefixes on the wire, and the plan reports the share of
prompt tokens that could at best be served from a prefix cache. Prompt
lengths are word counts labelled `estimated`, and the provider's
`prompt_tokens` and `cached_tokens` are recorded next to them. With
`--tokenizer` (optional `tokenizer` extra) every synthetic prompt is encoded
and checked to be exactly the trace length in that tokenizer, labelled
`tokenizer_exact`, with the tokenizer.json sha256 and hub commit recorded.
The chat template is not counted.

`run` sends requests through the shared load dispatcher at the scheduled
offsets and checks itself: dispatch lag percentiles go into the result, and
the verdict is `faithful`, `lagged` (p99 lag over `--max-dispatch-lag-s`) or
`incomplete`. With `--server-metrics-url` the run is bracketed by
`server-metrics` snapshots, so vLLM's prefix cache counters can be read
against the trace's planned reuse.

`--format aiperf-multi-turn` reads AIPerf `multi_turn` JSONL, following
`ai-dynamo/aiperf` at commit `fc7d61e`. A later turn is sent only after the
previous turn of its session completes, then after its `delay` or not before
its `timestamp`, as in AIPerf's fixed schedule. Its prompt resends the earlier
turns. No response text is stored, so each earlier answer is synthetic text
whose length is that turn's `output_length` (labelled `trace_declared`;
with `--tokenizer` it is exactly that many tokens and is checked).
AIPerf resends the live answers instead. Mooncake publishes no multi-turn
format: its `conversation_trace.jsonl` (`kvcache-ai/Mooncake` at `eca2c76`)
has no session field, so it is replayed open-loop with `--format mooncake`.

`--format burstgpt-sessions` reads the v2.0 `BurstGPT_3.csv` files
(`HPMLL/BurstGPT` README at `d895a53`) as sessions. Rows that share a
`Session ID` form one session, and a row with an empty `Session ID`, which
the README says only conversation mode sets, is a session of one request.
`Timestamp` plus `Elapsed time` is a request's recorded end, so a later turn
waits for the previous one, then for the recorded gap, as in `weka` and
`otel-genai`. In the published `BurstGPT_3.csv`, 3,950 of 55,920
conversations mix ChatGPT and GPT-4, so a `--model` or `--log-type` filter
that keeps part of a session is refused. BurstGPT has no cached token count
and does not say whether `Request tokens` includes earlier turns, so both are
recorded as unresolved and turns share no prompt prefix.

`--format azure-copilot-agent` reads the GitHub Copilot coding agent traces
(`Azure/AzurePublicDataset` spec at `6ada330`). Each line is a session and
each LLM call in its turns is one request, timed like `weka` and
`otel-genai`. `timestamp` is read as the call's end, with `timestamp` minus
`duration_ms` as its start. The spec does not say which it is and the upstream
`trace_loader.py` adds the duration, but in the 2026-06-06 day file that
reading makes 104,758 of 335,594 later calls overlap the previous call of
their session, against 10 read as the end. The per-call `tokens.cached` count
is the trace's own, so it is kept per request and in the run result as
`recorded_cached_prompt_tokens` (`trace_declared`), next to the provider's
`cached_prompt_tokens`. The trace has no prompt text or block ids, so prefix
sharing is recorded as unresolved. In the 2026-06-06 day file, `validate
--exclude-failed` reads 354,297 calls in 10,674 sessions and keeps 344,128 in
9,534: it drops 4,894 calls that did not succeed, 5,269 with no token counts
and 6 with zero prompt or completion tokens. Kept calls record 21.9 billion
cached of 24.9 billion prompt tokens. 173 sessions in that file start
before its `date`, some in January, so `validate` counts them.

`--format bailian` reads the Qwen Bailian usage traces
(`alibaba-edu/qwen-bailian-usagetraces-anon` README at `5f7439c`). Each line
is a request, and `parent_chat_id` links a request to the one before it, as
in AIPerf's `bailian_trace` loader (`ai-dynamo/aiperf` at `ebcdc98`). In all
four files at that commit a parent comes earlier in the file, has at most one
follow-up and sits one `turn` before it, so a parent link that breaks any of
these is refused. `input_length` includes the earlier turns, so each request
is one prompt of its declared length. `hash_ids` name 16-token blocks by their
content alone: in `qwen_traceA_blksz_16.jsonl` the same id appears at
different positions, so the Mooncake position and predecessor checks do not
apply, and prefix reuse now counts a block only when its whole prefix was seen
earlier. That leaves Mooncake and Weka, whose ids are chained, unchanged and
lowers the traceA estimate from 58.1% to 58.0% and traceB from 54.6% to 53.8%.
The trace has no request end and no cached tokens, so later turns wait for
the previous one and their own start, and both are recorded as unresolved.

| File at `5f7439c` | Requests | Sessions | Max turns | Reusable prefix, at most |
|---|---|---|---|---|
| `qwen_coder_blksz_16.jsonl` | 43,011 | 26,406 | 54 | 66.5% |
| `qwen_thinking_blksz_16.jsonl` | 10,812 | 9,612 | 16 | 46.2% |
| `qwen_traceA_blksz_16.jsonl` | 43,058 | 23,101 | 37 | 58.0% |
| `qwen_traceB_blksz_16.jsonl` | 172,800 | 172,800 | 1 | 53.8% |

### Evidence viewer Space

`spaces/evidence-viewer/` is a Gradio app for Hugging Face Spaces. It shows a
record's measurements with their provenance and its span tree, and it offers
the Perfetto and OTLP exports for download. The logic lives in `viewer.py`,
which does not import Gradio and is tested in CI. The bundled example record
is synthetic. `deploy-space.yml` deploys it on every release; the README in
that directory has the manual deploy commands.

It runs at
[siddhant-k-code/llmtracefx-evidence-viewer](https://huggingface.co/spaces/siddhant-k-code/llmtracefx-evidence-viewer)
on ZeroGPU. `app.py` defines one `@spaces.GPU` function that is never called,
because ZeroGPU will not start an app without one.

### README badges

CI, CodeQL, PyPI version, PyPI downloads (pepy.tech), license, supported
Python versions and a link to the perf gate.

### Awesome list entries

One line per list, in each list's existing format. Each list asks for one
pull request per entry and alphabetical placement.

| List | Pull request | Status |
| --- | --- | --- |
| `tensorchord/Awesome-LLMOps` | tensorchord/Awesome-LLMOps#1136 | Merged |
| `antranapp/awesome-mlx` | antranapp/awesome-mlx#62 | Merged |
| `rafska/Awesome-local-LLM` | rafska/awesome-local-llm#364 | Open |

Entries as submitted:

- `tensorchord/Awesome-LLMOps`, Observability section:
  `| [LLMTraceFX](https://github.com/Siddhant-K-code/LLMTraceFX) | Evidence-first LLM inference measurement: provenance on every metric, OTLP/Perfetto export, server /metrics attribution and a CI perf gate. | ![GitHub Badge](https://img.shields.io/github/stars/Siddhant-K-code/LLMTraceFX.svg?style=flat-square) |`
- `rafska/Awesome-local-LLM`, Explorers, Benchmarks, Leaderboards:
  `- [LLMTraceFX](https://github.com/Siddhant-K-code/LLMTraceFX) - measures local MLX, llama.cpp and OpenAI-compatible inference with per-value provenance and correctness-checked workloads, and gates regressions in CI.`
- `antranapp/awesome-mlx`, next to `mlx-bench`:
  `- [LLMTraceFX](https://github.com/Siddhant-K-code/LLMTraceFX): MLX-LM and Apple Instruments (Metal) evidence collection with provenance, Perfetto export and a regression gate.`

## November 2026 refresh

This survey was carried out on 2026-11-19. Each upstream claim below was read
in source at the commit or tag linked next to it, using `gh api` against the
file at that ref. Claims that rest only on release notes are marked as such.
It is analysis only: nothing listed here is built.

### Upstream versions checked

| Project | Release | Commit read |
| --- | --- | --- |
| vLLM | [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) | [`1ae1b64`](https://github.com/vllm-project/vllm/tree/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a) |
| SGLang | [v0.5.23](https://github.com/sgl-project/sglang/releases/tag/v0.5.23) | [`b6d4389`](https://github.com/sgl-project/sglang/tree/b6d4389a77970e31817536c3e182256fae6a6f73) |
| TensorRT-LLM | [v1.2.1](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.2.1), [v1.4.0rc4](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc4) | [`e6ecd28`](https://github.com/NVIDIA/TensorRT-LLM/tree/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8) |
| NVIDIA Dynamo | [v1.6.2](https://github.com/ai-dynamo/dynamo/releases/tag/v1.6.2) | [`8c7ca7b`](https://github.com/ai-dynamo/dynamo/tree/8c7ca7b348c26c2d012c5767972690588dea7f52) |
| llama.cpp | [b12535](https://github.com/ggml-org/llama.cpp/releases/tag/b12535) | [`f8caa5e`](https://github.com/ggml-org/llama.cpp/tree/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d) |
| mlx-lm | [v0.32.2](https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2) | [`c4c9c76`](https://github.com/ml-explore/mlx-lm/tree/c4c9c762cc797fd979fc98645f5db5112753bbe9) |
| Ollama | [v0.40.16](https://github.com/ollama/ollama/releases/tag/v0.40.16) | [`42ac2c0`](https://github.com/ollama/ollama/tree/42ac2c0c1e132c0b4f0d9cfcd4e7950f0c5470bc) |
| AIPerf | [v0.13.0](https://github.com/ai-dynamo/aiperf/releases/tag/v0.13.0) | [`ebcdc98`](https://github.com/ai-dynamo/aiperf/tree/ebcdc98ad69388b86564e25bc1a6976fc50051a7) |
| GuideLLM | [v0.8.1](https://github.com/vllm-project/guidellm/releases/tag/v0.8.1) | [`c3204f3`](https://github.com/vllm-project/guidellm/tree/c3204f37c5dbd51b5a4f3154c79894d5d2470d21) |
| inference-perf | [v0.7.0](https://github.com/kubernetes-sigs/inference-perf/releases/tag/v0.7.0) | [`c34e956`](https://github.com/kubernetes-sigs/inference-perf/tree/c34e9562620e24581b77641d4a76ee3ada4eb1ec) |
| llm-d-benchmark | v1.0.0 | [`0fb187f`](https://github.com/llm-d/llm-d-benchmark/tree/0fb187fbd34d571ee97c2383375a2e3b2491aa40) |
| OTel GenAI semconv | no tags | [`76e0c19`](https://github.com/open-telemetry/semantic-conventions-genai/tree/76e0c19e7fe11dc693fe258642363a438af4d3aa) |
| OTel semconv (hardware) | [v1.45.0](https://github.com/open-telemetry/semantic-conventions/releases/tag/v1.45.0) | [`fb30ca1`](https://github.com/open-telemetry/semantic-conventions/tree/fb30ca17193b551473b1f43c315482918ab6987c) |
| OTel Collector contrib | [v0.165.1](https://github.com/open-telemetry/opentelemetry-collector-contrib/releases/tag/v0.165.1) | tag |
| Perfetto | [v59.1](https://github.com/google/perfetto/releases/tag/v59.1) | [`1e9c61e`](https://github.com/google/perfetto/tree/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d) |
| DCGM | [v4.7.0](https://github.com/NVIDIA/DCGM/tree/v4.7.0) (tag only) | [`9fae286`](https://github.com/NVIDIA/DCGM/tree/9fae2867e6e5264fa0fca22a07dc898d591baa21) |
| dcgm-exporter | [4.9.0](https://github.com/NVIDIA/dcgm-exporter/releases/tag/4.9.0) | [`4e663a5`](https://github.com/NVIDIA/dcgm-exporter/tree/4e663a526c4624ad0e18ad816f09b7be2c5348a7) |
| nvidia-ml-py | [13.615.71](https://pypi.org/project/nvidia-ml-py/13.615.71/) | PyPI wheel |
| amdsmi | [27.2.0](https://pypi.org/project/amdsmi/27.2.0/) | [`1e91f3c`](https://github.com/ROCm/amdsmi/tree/1e91f3c1527617066f50c22f9ec4368fe82e1a3c) (rocm-7.2.4) |

### What is still current

The pins in use at the survey were not stale. The gaps below are about
signals LLMTraceFX does not read yet, not about names that moved. Follow up 7
has since moved the pins to the commits above.

- vLLM: every `name="vllm:..."` string in `vllm/v1/metrics/loggers.py` is the
  same at `c26c9bf` and `1ae1b64`, so the `server-metrics` vLLM profile still
  matches.
- SGLang: the only metric names added since `e55e2ee` are the
  `sglang:linker_*` family. Counter names end in `_total` in source, and the
  Prometheus parser already strips the suffix.
- llama.cpp: the server `/metrics` definitions in `tools/server/server-task.cpp`
  are unchanged between the `ebc9fb9` pin and `f8caa5e`. There is still no
  request counter, so `unverifiable` remains correct for llama.cpp windows.
- mlx-lm `main` is still `c4c9c76`, the pin used by `sweep-mlx`. Native MTP is
  still not merged (open PR
  [ml-explore/mlx-lm#990](https://github.com/ml-explore/mlx-lm/pull/990)), so
  the unsupported native-MTP record is still right.
- AIPerf `main` is 2 commits ahead of `fc7d61e`, and
  `profile_export_aiperf.json` is still schema `1.7`
  ([`export_models.py#L296`](https://github.com/ai-dynamo/aiperf/blob/ebcdc98ad69388b86564e25bc1a6976fc50051a7/src/aiperf/common/models/export_models.py#L296)).
- The GenAI conventions moved 4 commits past `e6658f1`, none of which change
  the metrics `export otlp-metrics` writes. Everything in them is still
  `development` stability.
- dcgm-exporter 4.9.0 is still the latest release. It still writes no sample
  timestamps and still defaults to a 30 s collect interval
  ([`defaults.go#L27`](https://github.com/NVIDIA/dcgm-exporter/blob/4e663a526c4624ad0e18ad816f09b7be2c5348a7/internal/pkg/appconfig/defaults.go#L27)).
- The DCGM Python bindings are still shipped only in the
  `datacenter-gpu-manager-python3` deb and rpm, not on PyPI.
- Ollama still has no Prometheus endpoint
  ([ollama/ollama#3144](https://github.com/ollama/ollama/issues/3144) is
  open).
- Perfetto still documents Chrome JSON as a supported input
  ([`other-formats.md`](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/docs/getting-started/other-formats.md)).

Two status changes affect the tables above:

- TGI is archived and in maintenance mode, with vLLM or SGLang recommended
  instead
  ([README](https://github.com/huggingface/text-generation-inference/blob/b4adbf2f6e2e721280bd0ea5f91d70f7d033f5ed/README.md)).
  The TGI profile keeps working against existing servers but should not grow.
- The Collector receiver is now registered as `otlp_json_file`, and
  `otlpjsonfile` is a deprecated alias that logs a warning. `start_at`
  defaults to `end`, so a Collector started after the file was written reads
  nothing unless it is set to `beginning`
  ([README](https://github.com/open-telemetry/opentelemetry-collector-contrib/blob/v0.165.1/receiver/otlpjsonfilereceiver/README.md)).

### New gaps by area

#### Speculative decoding telemetry

Every major server now exports draft and accepted token counts. LLMTraceFX
reads none of them, and the speculative decoding doctor compares client
latency only.

- vLLM: `vllm:spec_decode_num_drafts`, `_num_draft_tokens`,
  `_num_accepted_tokens`, `_num_verified_tokens`, and per position
  `_num_accepted_tokens_per_pos`
  ([`spec_decode/metrics.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/spec_decode/metrics.py#L251-L292)).
  `vllm bench serve` already writes `spec_decode_acceptance_rate`,
  `spec_decode_acceptance_length` and the per-position rates into its result
  file
  ([`serve.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/benchmarks/serve.py#L1386-L1399)),
  and `import vllm-bench` ignores them.
- SGLang: `sglang:spec_accept_length` and `spec_accept_rate` are gauges that
  keep the most recent value, so they cannot be diffed. The counter
  `sglang:spec_verify_calls_total` with `generation_tokens` gives a diffable
  accept length
  ([gauges](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/observability/metrics_collector.py#L548-L583),
  [counters](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/observability/metrics_collector.py#L1939-L1948)).
- TensorRT-LLM: `trtllm_spec_decode_num_draft_tokens_total`,
  `_num_accepted_tokens_total`, `trtllm_spec_decode_acceptance_length` and
  `trtllm_spec_decode_draft_overhead`
  ([`collector.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/metrics/collector.py#L550-L566)).
- llama.cpp: `llamacpp:spec_decode_num_drafts_total`,
  `_num_draft_tokens_total`, `_num_accepted_tokens_total` and
  `_num_accepted_tokens_per_pos_total{position}` were already present at the
  previous `ebc9fb9` pin
  ([`server-task.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/server/server-task.cpp#L1566-L1660))
  but are not in the profile. The response `timings` adds `draft_n` and
  `draft_n_accepted`
  ([`server-common.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/server/server-common.cpp#L146-L168)),
  which `sweep-llama-cpp` does not read.
- mlx-lm: `GenerationResponse.from_draft` marks each drafted token
  ([`generate.py`](https://github.com/ml-explore/mlx-lm/blob/c4c9c762cc797fd979fc98645f5db5112753bbe9/mlx_lm/generate.py#L287-L312)),
  so an in-process acceptance count is possible.

#### Per-request server timing in the response

Under load a Prometheus window is contaminated by design, so `sweep-api`
and `replay` get no server-side split. Several servers now return their own
per-request numbers with the response.

- vLLM `--enable-per-request-metrics` (since v0.25.0) adds a `metrics` object
  with `time_to_first_token_ms`, `queue_time_ms`, `generation_time_ms`,
  `mean_itl_ms` and, with `--per-request-spec-decode-metrics`, a
  `speculative_decoding` block
  ([`protocol.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/entrypoints/generate/base/protocol.py#L104-L136),
  [`cli_args.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/entrypoints/common/cli_args.py#L158-L159)).
  It covers `n == 1` and single prompts only.
- SGLang `meta_info` carries `cached_tokens`, `cached_tokens_details`,
  `reasoning_tokens` and the `spec_accept_rate`, `spec_accept_length` and
  `spec_verify_ct` fields
  ([`tokenizer_manager.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/managers/tokenizer_manager.py#L2929-L2950),
  [`spec_decoding_metrics.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/speculative/spec_decoding_metrics.py#L48-L65)).
- TensorRT-LLM returns `X-TRTLLM-Start-End-Time`, `X-TRTLLM-Step-Metrics`
  and `X-TRTLLM-Ctx-Chunk-Metrics` headers in Server-Timing format when the
  request sends `X-TRTLLM-return-metrics: 1`
  ([`perf_metrics.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/serve/perf_metrics.py#L20-L46)).
  `collect-api` stores headers but does not parse these.
- Ollama native responses add `prompt_eval_cached_count`
  ([`api/types.go`](https://github.com/ollama/ollama/blob/42ac2c0c1e132c0b4f0d9cfcd4e7950f0c5470bc/api/types.go#L683-L691))
  next to `total_duration`, `load_duration`, `prompt_eval_duration` and
  `eval_duration`. The OpenAI route drops the durations. `collect-ollama` and
  `sweep-ollama` read them from the native API.

#### KV and prefix cache tiers

`server-metrics` reads local prefix cache hits only. Servers now report where
a hit came from and how full the cache is.

- vLLM: `vllm:kv_cache_usage_perc`, `vllm:prompt_tokens_cached`,
  `vllm:prompt_tokens_by_source`, `vllm:prompt_tokens_cached_by_source`,
  `vllm:external_prefix_cache_queries` and `_hits`, and opt-in
  `vllm:kv_block_lifetime_seconds`
  ([`loggers.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/metrics/loggers.py#L634),
  [L772 to L802](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/metrics/loggers.py#L772-L802)).
  KV offload counters `vllm:kv_offload_{load,store}_*` replace the deprecated
  `vllm:kv_offload_total_*`
  ([`offloading/metrics.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py#L42-L55)).
- SGLang: `sglang:token_usage`, `kv_{available,evictable,used}_tokens`,
  HiCache host and storage counters, and the new `linker_*` family
  ([`metrics_collector.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/observability/metrics_collector.py#L418-L470)).
- TensorRT-LLM: `trtllm_prompt_cached_tokens_total`,
  `trtllm_prompt_cache_hit_tokens_total{cache_level,cache_tier}` and a KV
  cache utilization gauge
  ([`collector.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/metrics/collector.py#L323-L610)).
- llama.cpp: `llamacpp:prompt_tokens_cached_total`, while
  `llamacpp:prompt_tokens_total` excludes cached tokens
  ([`server-task.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/server/server-task.cpp#L1566-L1580)).
  The profile therefore under-reports prompt work on cache hits.

Usage gauges are point samples and must be recorded as before and after
values, not diffed.

#### Engines with no profile

- TensorRT-LLM `trtllm-serve` serves Prometheus text on
  `/prometheus/metrics` (its `/metrics` is JSON iteration stats) with
  `trtllm_request_success_total`, `trtllm_time_to_first_token_seconds`,
  `trtllm_request_queue_time_seconds`, prefill and decode histograms, and
  token counters
  ([`collector.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/metrics/collector.py#L226-L321)).
  It has a request counter, so windows can be attributed. The metrics only
  appear with `return_perf_metrics` and `enable_iter_perf_stats` on
  ([docs](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/docs/source/commands/trtllm-serve/performance-metrics-collection.md)),
  so a profile needs a "stats not enabled" result.
- Dynamo's frontend exposes `dynamo_frontend_requests_total`,
  `time_to_first_token_seconds`, `inter_token_latency_seconds`,
  `queued_requests` and KV router metrics such as
  `dynamo_component_router_kv_hit_rate`
  ([`prometheus_names.rs`](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/lib/runtime/src/metrics/prometheus_names.rs#L173-L290)).
  Engine metrics stay on a separate worker port, so a run needs two scrapes.
  Now built, see "Built from this refresh".

#### Benchmark harnesses and result formats

- AIPerf writes `profile_export.jsonl` with one record per request, plus
  `gpu_telemetry_export.json` and server metrics exports
  ([`working-with-profile-exports.md`](https://github.com/ai-dynamo/aiperf/blob/ebcdc98ad69388b86564e25bc1a6976fc50051a7/docs/tutorials/working-with-profile-exports.md)).
  `import aiperf` read only the summary, so its percentiles stayed
  `imported_derived`; `--records` now reads the per-request file. AIPerf also
  added multi-run confidence intervals (`--num-profile-runs`,
  `--confidence-level`) and HTTP connection timing
  ([`multi-run-confidence.md`](https://github.com/ai-dynamo/aiperf/blob/ebcdc98ad69388b86564e25bc1a6976fc50051a7/docs/tutorials/multi-run-confidence.md),
  [`http-trace-metrics.md`](https://github.com/ai-dynamo/aiperf/blob/ebcdc98ad69388b86564e25bc1a6976fc50051a7/docs/tutorials/http-trace-metrics.md)).
- GuideLLM reports confidence intervals for per-request metrics, warmup and
  cooldown windows, over-saturation stopping and throughput knee detection
  ([`metrics.md`](https://github.com/vllm-project/guidellm/blob/c3204f37c5dbd51b5a4f3154c79894d5d2470d21/docs/en/guides/metrics.md),
  [`knee_detection.md`](https://github.com/vllm-project/guidellm/blob/c3204f37c5dbd51b5a4f3154c79894d5d2470d21/docs/en/guides/knee_detection.md)).
  `sweep-api` reports nearest rank percentiles with no interval and no
  warmup exclusion.
- inference-perf separates server `usage` from client tokenization and counts
  mismatches, and reports price per million tokens
  ([`metrics.md`](https://github.com/kubernetes-sigs/inference-perf/blob/c34e9562620e24581b77641d4a76ee3ada4eb1ec/docs/metrics.md)).
  Now built for sweeps (follow up 16), see "Built from this refresh".
- llm-d's Benchmark Report v0.2.1 is the closest thing to a shared result
  format, with converters from GuideLLM, inference-perf, vLLM bench and AIPerf
  ([`schema.py`](https://github.com/llm-d/llm-d-benchmark/blob/0fb187fbd34d571ee97c2383375a2e3b2491aa40/benchmark-report/llmd_benchmark_report/artifacts/benchmark_report/v0_2/schema.py)).
- `import` covers vLLM bench, AIPerf, GuideLLM (report versions 1 and 2),
  SGLang bench_serving and trtllm-bench. SGLang's bench now lives in
  `sglang/benchmark/serving.py`, fetches `/server_info` into its result and
  has a `--cache-report` option
  ([`serving.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py)).
  GuideLLM `benchmarks.json` is version 2
  ([`report.py`](https://github.com/vllm-project/guidellm/blob/c3204f37c5dbd51b5a4f3154c79894d5d2470d21/src/guidellm/benchmark/schemas/report.py#L35-L45))
  and is now read by `import guidellm`; SGLang's JSONL is read by
  `import sglang-bench`, the `trtllm-bench --report_json` file by
  `import trtllm-bench` and `llama-bench -o json` or `-o jsonl` by
  `import llama-bench`.

#### Trace replay formats

Mooncake, Weka (Claude Code sessions) and OpenTelemetry GenAI spans are now
the common replay formats. GuideLLM reads all three
([`trace_replay.md`](https://github.com/vllm-project/guidellm/blob/c3204f37c5dbd51b5a4f3154c79894d5d2470d21/docs/en/guides/trace_replay.md#L9-L14)),
inference-perf reads Weka and OTel
([`otel_trace_replay.md`](https://github.com/kubernetes-sigs/inference-perf/blob/c34e9562620e24581b77641d4a76ee3ada4eb1ec/docs/otel_trace_replay.md)),
and AIPerf added `bailian_trace`, `weka_trace` and DAG replay
([`plugins.yaml`](https://github.com/ai-dynamo/aiperf/blob/ebcdc98ad69388b86564e25bc1a6976fc50051a7/src/aiperf/plugin/plugins.yaml)).
LLMTraceFX now reads all three (`--format weka` and `--format otel-genai`), so
an `export otlp` run replays as it is. Azure
published GitHub Copilot coding agent traces with per-call cached token counts
([`GitHubCopilotCodingAgentDataset2026.md`](https://github.com/Azure/AzurePublicDataset/blob/6ada3303f998fabc0ce5f7dca2c7cb568e4e77d0/GitHubCopilotCodingAgentDataset2026.md)),
which `--format azure-copilot-agent` reads, and BurstGPT v2.0 added a
`Session ID` column, which `--format burstgpt` ignores and
`--format burstgpt-sessions` groups by.

#### OpenTelemetry and Perfetto

- The GenAI conventions define `gen_ai.usage.cache_read.input_tokens` and
  `gen_ai.usage.reasoning.output_tokens` span attributes
  ([`registry.yaml`](https://github.com/open-telemetry/semantic-conventions-genai/blob/76e0c19e7fe11dc693fe258642363a438af4d3aa/model/gen-ai/registry.yaml#L312-L359))
  and `gen_ai.client.inference.usage.*` counters including cache read, cache
  write and reasoning tokens
  ([`token-metrics.yaml`](https://github.com/open-telemetry/semantic-conventions-genai/blob/76e0c19e7fe11dc693fe258642363a438af4d3aa/model/gen-ai/token-metrics.yaml#L17-L101)).
  `export otlp` already wrote these span attributes from API evidence usage,
  though only the cache read was tested, and `replay --format otel-genai`
  ignored them. Both are now covered (see "Built from this refresh"). The
  counters were skipped earlier because modality is unknown; the cache and
  reasoning attributes have no such problem.
- The conventions still have no server queue, KV cache, speculative decoding
  or energy metrics. Only open proposals exist
  ([semantic-conventions-genai#87](https://github.com/open-telemetry/semantic-conventions-genai/issues/87)).
  `llmtracefx.*` names remain the right choice for those.
- The hardware conventions define `hw.energy` (J, counter) and `hw.power`
  (W, gauge) with `hw.type=gpu`, at development stability
  ([`common-metrics.yaml`](https://github.com/open-telemetry/semantic-conventions/blob/fb30ca17193b551473b1f43c315482918ab6987c/model/hardware/common-metrics.yaml#L4-L55)).
  `export otlp-metrics` now writes `hw.energy` too (see "Built from this
  refresh"). `hw.power` is instantaneous, so the average stays custom.
- vLLM's own traces use one `llm_request` span with custom
  `gen_ai.latency.*` attributes and the older `gen_ai.usage.prompt_tokens`
  name
  ([`tracing/utils.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/tracing/utils.py#L15-L44)).
  `import vllm-otlp` now reads them (see "Built from this refresh"), and
  `import sglang-otlp` reads SGLang's and `import trtllm-otlp` reads
  TensorRT-LLM's.
- Perfetto recommends its protobuf format for custom tools, with named
  counter tracks, async slices, flows and debug annotations, written with the
  pure Python `perfetto.trace_builder` (PyPI `perfetto` 0.59.1)
  ([`converting.md`](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/docs/getting-started/converting.md)).
  `export perfetto` writes Chrome JSON, where `X` slices must nest. Now
  covered by `export perfetto-proto` (see "Built from this refresh").

#### GPU telemetry

- NVML: `nvmlDeviceGetFieldValues` with `NVML_FI_DEV_POWER_INSTANT` returns
  timestamped instantaneous power. `gpu-energy` now uses it and falls back
  to `nvmlDeviceGetPowerUsage`, a smoothed average on recent drivers.
  `nvmlDeviceGetProcessUtilization` reports per-PID SM use since a
  timestamp, which catches a process that started and finished between two
  process-list polls. `gpu-energy` now reads it on every poll. GPM (`nvmlGpmSampleGet`) gives SM occupancy and
  tensor activity on Hopper and newer. All are in
  [nvidia-ml-py 13.615.71](https://pypi.org/project/nvidia-ml-py/13.615.71/).
- dcgm-exporter 4.9.0 lists `DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL` as its
  default energy counter, where older releases listed the millijoule
  `DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION`
  ([`default-counters.csv`](https://github.com/NVIDIA/dcgm-exporter/blob/4e663a526c4624ad0e18ad816f09b7be2c5348a7/etc/default-counters.csv)),
  which `gpu-energy` already reads. The exporter does not report the collect
  interval in effect, so the evidence now records the interval used and its
  basis.
- AMD: `amdsmi_get_energy_count` returns the energy accumulator with its own
  timestamp, and `amdsmi_get_gpu_process_list` gives a process list
  ([`amdsmi_interface.py`](https://github.com/ROCm/amdsmi/blob/1e91f3c1527617066f50c22f9ec4368fe82e1a3c/py-interface/amdsmi_interface.py#L4269-L4288)).
  Now built as `gpu-energy --source amdsmi`, see "Built from this refresh".

#### Not gaps

- Prometheus native histograms: vLLM and SGLang still expose classic
  histograms in text format, which the parser reads, including optional
  sample timestamps.
- MLX moved memory APIs from `mx.metal.*` to `mx.*`
  ([`memory.cpp`](https://github.com/ml-explore/mlx/blob/14dc9c673bce9a51dca4e58f5b2ccae80736431d/python/src/memory.cpp#L14-L150)).
  The MLX collector already looks for the top level names first.
- llama.cpp `timings.cache_n`, `prompt_ms` and `predicted_ms` are already read
  by `sweep-llama-cpp`.

### Built from this refresh

- Speculative decoding acceptance: `server-metrics` derives acceptance rate,
  length and per-position rates from the vLLM, SGLang, llama.cpp and
  TensorRT-LLM counters, the speculative doctor uses them when present, and
  `import vllm-bench` reads the `spec_decode_*` keys (#171, #172).
- Per-request server numbers from the response: vLLM `metrics`, SGLang
  `sglext`, TensorRT-LLM `trtllm.perf_metrics` and llama.cpp `draft_n` in
  `collect-api`, `sweep-api`, `replay run` and `sweep-llama-cpp` (#174).
- Cached prompt tokens by tier, KV usage point samples, vLLM KV offload,
  llama.cpp cached prompt tokens, and a TensorRT-LLM profile (#172).
- `replay --format weka` and `--format otel-genai`, which replays
  `export otlp` output (#173).
- `replay --format burstgpt-sessions` groups BurstGPT v2.0 rows by
  `Session ID` and times later turns from `Timestamp` plus `Elapsed time`
  (follow up 14, checked against the
  [README at `d895a53`](https://github.com/HPMLL/BurstGPT/blob/d895a53bb7b8ec137d0d2fe203b335835a78c10a/README.md#schema)).
- `export perfetto-proto`: a native Perfetto protobuf trace of one run or a
  load sweep, with power and in-flight counter tracks, overlapping request
  slices and dispatch lag flows. See
  [`export perfetto-proto`](#export-perfetto-proto).
- `replay --format azure-copilot-agent` replays GitHub Copilot coding agent
  sessions and keeps each call's recorded cached prompt tokens next to the
  provider's (follow up 14, checked against the
  [spec at `6ada330`](https://github.com/Azure/AzurePublicDataset/blob/6ada3303f998fabc0ce5f7dca2c7cb568e4e77d0/GitHubCopilotCodingAgentDataset2026.md)).
- `replay --format bailian` replays Qwen Bailian usage traces as sessions
  linked by `parent_chat_id`, with 16-token `hash_ids` for prefix sharing
  (follow up 14, checked against the
  [README at `5f7439c`](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/5f7439c51ec248a0c585f7d90a41a6f57773b912/README.md#data-specification-of-the-traces)).
- GenAI cache and reasoning token attributes: `export otlp` writes
  `gen_ai.usage.cache_read.input_tokens`,
  `gen_ai.usage.cache_write.input_tokens` and
  `gen_ai.usage.reasoning.output_tokens` only when the provider reported
  them, and `replay --format otel-genai` reads them back, accepts the
  pre-v0.1.0 `cache_creation` name, refuses parts larger than their total and
  records their sums. Checked against
  [`registry.yaml`](https://github.com/open-telemetry/semantic-conventions-genai/blob/4181b1ebe55da7edb3538636c45ae64af369b5ef/model/gen-ai/registry.yaml#L315-L371),
  where all three are at development stability.
- AIPerf per-request import: `import aiperf --records profile_export.jsonl`
  computes LLMTraceFX's own percentiles, intervals and goodput (#190).
- SGLang bench import: `import sglang-bench` reads one run from a
  `bench_serving` JSONL file, derives failed requests from the
  `--output-details` error list and gates on the copied statistics
  (follow up 10).
- trtllm-bench import: `import trtllm-bench` reads a `--report_json` file,
  takes the concurrency the report omits from `--concurrency` and gates on
  the copied statistics (follow up 10).
- llama-bench import: `import llama-bench` reads one test from a
  `-o json` or `-o jsonl` file, checks the means against the per-repetition
  samples and gates on tokens per second and repetition time, with the
  llama.cpp build as run metadata so builds can be compared (follow up 10).
- vLLM bench server timings: `import vllm-bench` reads the per-request
  `server_ttfts` and `server_queue_times` lists that `--save-detailed` writes
  when the server runs with `--enable-per-request-metrics`, and summarises
  them into `server_ttft_ms` and `server_queue_time_ms` (`derived`, sample
  provenance `server_reported`) that `gate` accepts (follow up 3). vLLM
  writes no summary keys for them.
- Native Ollama collection: `collect-ollama` and `sweep-ollama` stream
  `/api/chat` or `/api/generate` and record `load_duration`,
  `prompt_eval_duration`, `eval_duration`, `total_duration` and the token
  counts, including `prompt_eval_cached_count`, as `provider_reported`
  (follow up 11).
- Re-pins (follow up 7): `sweep-llama-cpp` records llama.cpp `f8caa5e`
  (b12535) as its `upstream_reference`, `export otlp-metrics` cites GenAI
  semconv `76e0c19`, and the vLLM and SGLang citations point at `1ae1b64`
  and `b6d4389`. Every metric and attribute name LLMTraceFX reads exists
  unchanged at the new commits, so no name needed dual handling. The README
  shows a Collector config with the `otlp_json_file` receiver and
  `start_at: beginning`, checked with otelcol-contrib 0.165.0.
- TGI is a legacy profile (follow up 17): the `--runtime` and
  `--server-metrics-runtime` help says so, and TGI evidence carries a note
  that the server is archived upstream, which `server-metrics diff` also
  prints to stderr. Parsing, attribution and exit codes are unchanged.
- NVML instant power and per-process utilization: `gpu-energy record` samples
  `NVML_FI_DEV_POWER_INSTANT` (field 186) with its driver timestamp and
  integrates over those timestamps, falling back to `nvmlDeviceGetPowerUsage`
  with `instant_fallback_reason` recorded. It reads
  `nvmlDeviceGetProcessUtilization` on every poll, keeps the samples, and
  classifies PIDs seen only there, so a process between polls contaminates
  the window instead of being missed (follow up 4, checked against
  [nvidia-ml-py 13.615.71](https://pypi.org/project/nvidia-ml-py/13.615.71/)).
- AMD energy through amdsmi (follow up 13): `gpu-energy capability` and
  `record` take `--source amdsmi`. `record` polls `amdsmi_get_energy_count`
  and keeps every accumulator read with its driver timestamp. `energy` is
  the sum of the deltas times the reported `counter_resolution`
  (`measured_native`) and `average_power` divides it by the driver timestamp
  span. A backward step counts as one 32 bit wrap only when the implied
  power stays under twice the power cap; otherwise it is refused as
  `counter_reset`, and a step that could hide a whole wrap is refused as
  `step_could_hide_wrap`. `amdsmi_get_gpu_process_list` feeds the same
  attribution as NVML, and compute partitioning other than SPX makes the
  window `unverifiable`. Checked against amdsmi `1e91f3c` (rocm-7.2.4):
  [`amdsmi_get_energy_count`](https://github.com/ROCm/amdsmi/blob/1e91f3c1527617066f50c22f9ec4368fe82e1a3c/py-interface/amdsmi_interface.py#L4269-L4288),
  [`amdsmi_get_gpu_process_list`](https://github.com/ROCm/amdsmi/blob/1e91f3c1527617066f50c22f9ec4368fe82e1a3c/py-interface/amdsmi_interface.py#L2964-L3004),
  the unit and timestamp docs in
  [`amdsmi.h`](https://github.com/ROCm/amdsmi/blob/1e91f3c1527617066f50c22f9ec4368fe82e1a3c/include/amd_smi/amdsmi.h#L3266-L3299),
  the 15.3 uJ resolution in
  [`rocm_smi.cc`](https://github.com/ROCm/amdsmi/blob/1e91f3c1527617066f50c22f9ec4368fe82e1a3c/rocm_smi/src/rocm_smi.cc#L65)
  and the joule conversion in
  [`amdsmi_commands.py`](https://github.com/ROCm/amdsmi/blob/1e91f3c1527617066f50c22f9ec4368fe82e1a3c/amdsmi_cli/amdsmi_commands.py#L2540-L2542).
  The 32 bit counter and the 2^-16 J unit come from Linux v6.12
  [`kgd_pp_interface.h`](https://github.com/torvalds/linux/blob/adc218676eef25575469234709c2d87185ca223a/drivers/gpu/drm/amd/include/kgd_pp_interface.h#L500),
  so the evidence notes the energy can read about 0.27% high.
- dcgm-exporter collect interval: `power_sampling.collect_interval` records
  the interval and its basis, and each bracket states
  `expected_max_overhead_ms` and `min_command_ms_for_required_share`
  (follow up 9, default from
  [`defaults.go#L27`](https://github.com/NVIDIA/dcgm-exporter/blob/4e663a526c4624ad0e18ad816f09b7be2c5348a7/internal/pkg/appconfig/defaults.go#L27)).
- NVIDIA Dynamo profile with a worker scrape (follow up 2), checked against
  `ai-dynamo/dynamo` at
  [`8c7ca7b`](https://github.com/ai-dynamo/dynamo/tree/8c7ca7b348c26c2d012c5767972690588dea7f52).
  The frontend counts `requests_started_total` and raises `active_requests`
  when a request is admitted, and counts `requests_total` (with `status` and
  `error_type`) and observes `request_duration_seconds` when it ends
  ([`metrics.rs`](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/lib/llm/src/http/service/metrics.rs#L2293-L2304),
  [Drop](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/lib/llm/src/http/service/metrics.rs#L2377-L2392)), so all three
  are request checks. TTFT and the prompt length are observed once per
  request and ITL once per output token
  ([`observe_response`](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/lib/llm/src/http/service/metrics.rs#L2748-L2843)).
  `dynamo_frontend_metrics_start_time_seconds` is fixed per exporter and
  detects restarts
  ([L161-L183](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/lib/llm/src/http/service/metrics.rs#L161-L183)). The KV
  reuse funnel counters and `router_input_sequence_tokens` carry `phase` and
  `model`, and `router_kv_hit_rate` is a prediction at routing time
  ([`kv_router/metrics.rs`](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/lib/llm/src/kv_router/metrics.rs#L1128-L1218)).
  The funnel ratios read the `aggregated` and `prefill` phases, because
  disaggregated decode attempts route the prompt again but do not report
  reuse, and missing reports count as zero
  ([catalog](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/docs/fern/pages/reference/observability/metrics-catalog.mdx#L462-L481)). A
  decode attempt that prefills locally under conditional disaggregation is
  left out of the ratios, and multimodal ratios can exceed 1. The router's
  own request counters count once per hop
  ([catalog](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/docs/fern/pages/reference/observability/metrics-catalog.mdx#L445-L460)), so they
  are not request checks. `--metrics-prefix` and `DYN_METRICS_PREFIX` rename
  the request families but not the start time gauge
  ([catalog](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/docs/fern/pages/reference/observability/metrics-catalog.mdx#L58-L69)), so such a
  scrape is detected and reported as `stats_not_enabled`. A
  `dynamo.mocker` worker serves imitation `vllm:`, `sglang:` and `trtllm_`
  metrics
  ([catalog](https://github.com/ai-dynamo/dynamo/blob/8c7ca7b348c26c2d012c5767972690588dea7f52/docs/fern/pages/reference/observability/metrics-catalog.mdx#L37-L56)), which the
  worker window diffs as if an engine had produced them.
- Client and server token reconciliation, and cost per token, in sweeps
  (follow up 16). `sweep-api --client-tokenizer` counts each request's
  prompt messages and answer text, and `sweep-llama-cpp` counts the streamed
  token ids. Each point's `token_reconciliation` block puts both counts side
  by side with their provenance and the server minus client difference.
  inference-perf keeps both counts too, but its `prompt_tokens` and
  `output_tokens` fall back to the client count when the server sent none,
  and `use_server_output_tokens` picks which one its per-token metrics use
  ([`metrics.md`](https://github.com/kubernetes-sigs/inference-perf/blob/c34e9562620e24581b77641d4a76ee3ada4eb1ec/docs/metrics.md)).
  Here there is no fallback and no switch. `sweep-api --pricing` adds a
  `cost` block per point with cost per request, per output token and per
  million output and total tokens, from provider-reported usage only, and
  marks it `unresolved` with reasons when usage or a pricing entry is
  missing. inference-perf's price per million output tokens comes from
  accelerator time; that is not built.
- vLLM KV events and profiler artifacts for the cache auditor (follow up
  20): `llmtracefx-cache-audit vllm-kv-record` subscribes to the ZeroMQ KV
  event publisher, fills sequence gaps from the replay endpoint and writes
  `BlockStored`, `BlockRemoved` and `AllBlocksCleared` as `engine_attested`
  cache event records. `vllm-kv-decode` reads saved frames, and
  `vllm-profile-capture` drives `/start_profile` and `/stop_profile` and
  copies the torch or proton files with digests. Output sits next to a
  bundle, linked by its `run_id` and manifest digest, and is checked with
  `verify-linked-evidence`. It is never claim eligible: `BlockStored` also
  reports prefix cache reuse
  ([`block_pool.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/core/block_pool.py#L346-L397))
  and events carry no request ID. Protocol checked against
  [`kv_events.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/distributed/kv_events.py#L313-L567)
  at `1ae1b64`. pyzmq is optional and msgspec is not needed.
- `hw.energy` (follow up 8): `export otlp-metrics` writes the per GPU energy
  from `gpu_energy_evidence.json` as the hardware metric `hw.energy`, in
  addition to `llmtracefx.gpu.energy`. Each point is a delta monotonic sum in
  J for one GPU over one evidence window, with `hw.type=gpu`, `hw.id` set to
  the SHA-256 of the GPU UUID, and `hw.name`
  ([`common-metrics.yaml`](https://github.com/open-telemetry/semantic-conventions/blob/fb30ca17193b551473b1f43c315482918ab6987c/model/hardware/common-metrics.yaml#L4-L16),
  [`common.yaml`](https://github.com/open-telemetry/semantic-conventions/blob/fb30ca17193b551473b1f43c315482918ab6987c/model/hardware/common.yaml#L4-L12)).
  A GPU with no UUID, and windows that overlap on the same GPU, are left out
  with a note. Checked with Collector contrib 0.165.0: `otlp_json_file`
  parsed it, and with the `delta_to_cumulative` processor the `prometheus`
  exporter added two windows with a gap between them into one
  `hw_energy_joules_total`. Without the processor it kept only the latest
  window.
- vLLM engine traces: `import vllm-otlp <traces> --model M` reads the
  OTLP/JSON file the Collector file exporter writes and maps each
  `llm_request` span (scope `vllm.tracing.otel`, one per finished sequence)
  to `ttft_ms`, `e2e_ms`, `queue_time_ms`, `prefill_time_ms`,
  `decode_time_ms` and `inference_time_ms`, with nearest-rank statistics
  labelled `derived` and `sample_provenance: measured_native`
  ([`output_processor.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/engine/output_processor.py#L944-L1004),
  [`tracing/otel.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/tracing/otel.py#L180-L210)).
  vLLM defaults every timestamp to 0
  ([`stats.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/metrics/stats.py#L271-L280)),
  so a 0 queue time, and the prefill and inference times that subtract a
  missing timestamp, are left out and listed in `unresolved` with a count
  per reason
  ([`stats.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/metrics/stats.py#L596-L630)).
  vLLM sets the first token time from the first engine output even when it
  carries no token
  ([`stats.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/metrics/stats.py#L539-L579)),
  so a span with 0 completion tokens (an engine abort or error) keeps only
  its e2e and queue times. With `n > 1` each sequence gets its own span
  under one `gen_ai.request.id`, so the import then counts sequences and
  leaves the input token total unresolved.
  The span names no model and records no finish reason, so `--model` is
  required and the failed count stays unresolved, which keeps these files
  out of `gate`.
- SGLang engine traces: `import sglang-otlp <traces>` maps each request root
  span (` Req <rid>`, `module` `sglang::request`, scope `sglang server`)
  ([`trace.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/observability/trace.py#L574-L607))
  to `ttft_ms`, `e2e_ms`, `prefill_time_ms`, `decode_time_ms` and
  `inference_time_ms`, labelled like `vllm-otlp`
  ([`req_time_stats.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/observability/req_time_stats.py#L592-L619)).
  SGLang writes no queue time, so prefill and inference include the
  scheduler queue. Without `--enable-metrics` a non-streaming request's first
  token is timed at its first output batch
  ([`tokenizer_manager.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/managers/tokenizer_manager.py#L3105-L3117),
  [`output_streamer.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/managers/scheduler_components/output_streamer.py#L184-L199)),
  so TTFT, prefill and decode are mapped only with `--first-token-timed`.
  The finish reason, model and token counts come from
  [`tokenizer_manager.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/managers/tokenizer_manager.py#L4267-L4335);
  `abort` spans are counted in `run` and left out. A request rejected before
  dispatch ends no span
  ([`tokenizer_manager.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/managers/tokenizer_manager.py#L4176-L4200)),
  so the failed count stays unresolved and `gate` does not use these files.
  Spans of `n > 1` requests are skipped, because their prefix-cache warmup
  span looks like a sample
  ([`tokenizer_manager.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/managers/tokenizer_manager.py#L2446-L2500)).
  Disaggregated prefill and decode spans are not mapped.
- TensorRT-LLM engine traces: `import trtllm-otlp <traces> --model <id>` maps
  each `llm_request` span (scope `trt.llm`,
  [`llm.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/llmapi/llm.py#L543))
  to `ttft_ms`, `e2e_ms` and `queue_time_ms`, labelled like `vllm-otlp`
  ([`result.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/executor/result.py#L940-L1041),
  [`perf_utils.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/metrics/perf_utils.py#L57-L125)).
  A -1 (no value) is left out, and so is a TTFT or e2e of 0, which
  `perf_utils.py` never writes; a queue time of 0 is kept. TensorRT-LLM
  writes a span only for a finished request with perf metrics, so the failed
  count stays unresolved and `gate` does not use these files; `cancelled`
  and `timeout` spans are counted in `run`
  ([`result.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/executor/result.py#L494-L536)).
  `n > 1` spans carry one candidate's tokens with another's latencies and are
  skipped, as are spans that show a disaggregated deployment: `not_finished`,
  `length` with `max_tokens` 1 as a context server ends
  ([`llm.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/llmapi/llm.py#L879-L885)),
  or a nonzero KV cache transfer time. Beam search writes one span per beam
  with the same request id
  ([`result.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/executor/result.py#L731-L740)),
  so spans that share a request id are skipped. The span names neither the
  server role nor `best_of`, so a trace should come from an aggregated server.
  The span names no model, so `--model` is required.
- Benchmark Report v0.2 export (follow up 15): `export benchmark-report`
  writes each point of a sweep as an llm-d Benchmark Report `0.2.1` file,
  checked against
  [`schema.py`](https://github.com/llm-d/llm-d-benchmark/blob/0fb187fbd34d571ee97c2383375a2e3b2491aa40/benchmark-report/llmd_benchmark_report/artifacts/benchmark_report/v0_2/schema.py)
  and validated in tests against the committed `br_v0_2_json_schema.json`
  from that commit. TTFT, TPOT (the same (E2E - TTFT) / (tokens - 1)
  definition) and E2E map to `ms` and `ms/token`, token and request rates to
  `tokens/s` and `queries/s`. Inter-token latency, normalized TPOT, standard
  deviation and `scenario.stack` are left out, not invented. Single-request
  records are refused, since a report describes one offered load. See
  [`load-sweeps.md`](load-sweeps.md#benchmark-report-v02-export).

## Follow ups not built here

Sizes: **S** is about a day, one module and its tests. **M** is a few days: a
new profile, importer or subcommand with fixtures. **L** is a week or more: a
new execution model or output format.

Ranked by value to the evidence model against cost:

1. **GenAI cache and reasoning token attributes in `export otlp` (S).**
   **Built**, see "Built from this refresh".
2. **Dynamo frontend profile with a worker scrape (M).**
   **Built**, see "Built from this refresh".
3. **Extend `import vllm-bench` to `server_ttfts` fields (S).** **Built**,
   see "Built from this refresh".
4. **NVML instant power and per-process utilization (S, then M).**
   **Built**, see "Built from this refresh".
5. **Confidence intervals and warmup exclusion in sweeps (M). Built.**
    Sweep percentiles now get a distribution-free 95% interval when there
    are enough requests, and
    `--warmup-requests` leaves the first requests of each point out of the
    summaries. See [`docs/load-sweeps.md`](load-sweeps.md#confidence-intervals).
6. **AIPerf `profile_export.jsonl` import (M). Built.**
    `import aiperf --records` lets `gate` use LLMTraceFX's own percentiles,
    intervals and goodput instead of `imported_derived` ones. See
    [`import vllm-bench` and `import aiperf`](#import-vllm-bench-import-aiperf-and-import-guidellm).
7. **Re-pins and the Collector receiver rename (S). Built.** Re-pin vLLM,
    SGLang, llama.cpp and the GenAI conventions to the commits above, and
    document `otlp_json_file` with `start_at: beginning`. See "Built from
    this refresh".
8. **`hw.energy` alongside `llmtracefx.gpu.energy` (S).** **Built**, see
    "Built from this refresh".
9. **Record the dcgm-exporter collect interval (S).**
    **Built**, see "Built from this refresh".
10. **Importers for SGLang bench, GuideLLM, `trtllm-bench` and `llama-bench`
    (M each).** Each brings results users already have into `gate`.
    **GuideLLM built as `import guidellm`** (summary statistics; reading its
    per-request lists is a follow-up). **SGLang bench built as
    `import sglang-bench`.** **`trtllm-bench` built as
    `import trtllm-bench`.** **`llama-bench` built as `import llama-bench`.**
    **Complete.**
11. **Native Ollama collector (M).** Its `/api/*` responses carry load,
    prompt and eval durations and the new cached count, which the OpenAI
    route drops. **Built as `collect-ollama` and `sweep-ollama`.**
12. **Perfetto protobuf export (M to L). Built** as `export perfetto-proto`.
    Counter tracks, overlapping request slices and flows show power, sweeps
    and requests together; JSON stays as the fallback. See
    [`export perfetto-proto`](#export-perfetto-proto).
13. **AMD energy through `amdsmi` (M). Built.** It has a timestamped energy
    counter and a process list, so it fits the existing attribution model.
    See "Built from this refresh".
14. **Azure Copilot agent traces, Bailian traces and BurstGPT sessions in
    `replay` (M, M, S).** These are the newest public traces with sessions
    and cached token counts. **Built** as `--format burstgpt-sessions`,
    `--format azure-copilot-agent` and `--format bailian`. See "Built from
    this refresh".
15. **Benchmark Report v0.2 export (M). Built.** llm-d uses it to compare
    harnesses, so it is a route into that tooling. See "Built from this
    refresh".
16. **Client and server token reconciliation, and cost per token in sweeps
    (S to M). Built.** See "Built from this refresh" and
    [`docs/load-sweeps.md`](load-sweeps.md#token-reconciliation-and-cost-per-token).
17. **Mark the TGI profile as legacy (S). Built.** TGI is archived. See
    "Built from this refresh".
18. **Import engine OTLP traces from vLLM, SGLang and TensorRT-LLM (L).**
    Server span timings would be `measured_native`, but each engine uses its
    own span layout. **Built** as `import vllm-otlp`, `import sglang-otlp`
    and `import trtllm-otlp`, see "Built from this refresh".
19. **Tool-calling, multimodal and embeddings workloads (L each).** Only if
    the scope widens beyond text generation.
20. **vLLM KV event subscriber and profiler artifact capture (M).** Optional
    deeper evidence for the KV cache auditor. **Built**, see "Built from this
    refresh".
26. Getting rafska/awesome-local-llm#364 reviewed. It has been open with no
    review since it was filed (last updated 2026-11-09).

## Roadmap (2026-11-29)

This section plans what to build next. It is a plan, not a measurement. The
linked issues are demand signals, read on 2026-11-29; none of them is a claim
about LLMTraceFX.

The goal is to become the tool people use to audit hosted and local inference:
does the endpoint behave the way it claims, and is the evidence good enough to
say so? AIPerf's roadmap
([ai-dynamo/aiperf#1009](https://github.com/ai-dynamo/aiperf/issues/1009))
adds accuracy, power and trace replay, so "performance plus correctness" will
not stay unique. Provenance labels, refusal semantics and evidence that can be
checked later are harder to copy, and the items below lean on them.
Progress is tracked in [#231](https://github.com/Siddhant-K-code/LLMTraceFX/issues/231).

### Diagnosis

Three structural problems held adoption back:

1. **Heavy install.** The legacy analyzer's web and dataframe stack was a core
   dependency, against the stdlib-only optimizer promise. **Fixed**, see below.
2. **The Quickstart measures nothing.** It ends in a dry-run plan, so a new
   user never sees a verdict.
3. **The correctness check could not be extended.** Every verdict ran on the
   three built-in workloads, so there was nothing realistic to verify against.
   **Fixed** by workload packs, see below.

### Demand that fits the evidence model

| Need | Signals | Fit |
| --- | --- | --- |
| Hosted-provider integrity | [MoonshotAI/K2-Vendor-Verifier](https://github.com/MoonshotAI/K2-Vendor-Verifier), [MoonshotAI/Kimi-Vendor-Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier), [MiniMax-AI/MiniMax-Provider-Verifier](https://github.com/MiniMax-AI/MiniMax-Provider-Verifier) | Each model vendor maintains its own checker. A neutral one with pinned sampling and published evidence is missing |
| Benchmark validity | [ai-dynamo/aiperf#1656](https://github.com/ai-dynamo/aiperf/issues/1656), [vllm-project/guidellm#216](https://github.com/vllm-project/guidellm/issues/216), [kubernetes-sigs/inference-perf#913](https://github.com/kubernetes-sigs/inference-perf/issues/913) | Harnesses report results that are wrong without failing. A shared conformance corpus would catch these |
| Verifiable benchmark evidence in PRs | [vllm-project/vllm#61698](https://github.com/vllm-project/vllm/issues/61698) | Hash-bound result bundles are what the RFC lacks |
| Silent local-engine failures | [ml-explore/mlx-lm#980](https://github.com/ml-explore/mlx-lm/issues/980) | Same shape as the vLLM KV truth audit: a feature is claimed but its effect is not observed |
| Ollama metrics | [ollama/ollama#3144](https://github.com/ollama/ollama/issues/3144) | `collect-ollama` already reads the native timings |
| Apple energy per token | [ml-explore/mlx-lm#2051](https://github.com/ml-explore/mlx-lm/issues/2051) | No `powermetrics` path yet |

### Now: adoptable and extensible

| # | Item | Size | Status |
| --- | --- | --- | --- |
| N1 | Slim install: the base package has no dependencies; the legacy scripts need the `legacy` extra and exit 2 with an install hint without it | S | **Built** |
| N2 | Workload packs: `workloads generate-matrix --workload-pack` with content-bound versions, embedded in the manifest | M | **Built** for `structured_json`, `prose_reasoning`, `needle_at_depth`, `json_schema` and `tool_call` |
| N3 | A Quickstart that runs against a local Ollama, llama.cpp or mlx-lm server and ends in a real verdict | S | **Built**: tested with Ollama and `mlx_lm.server`, and a test runs the README commands against a fake server |
| N4 | A docs site with a generated CLI reference, so the README can be short | S to M | **Built**: the [CLI reference](cli/index.md) is generated from the parsers and checked by a test, the [docs site](https://siddhant-k-code.github.io/LLMTraceFX/) is built with Zensical, deployed to GitHub Pages from main, and fails CI on a broken link or anchor, and the README keeps the pitch, install, Quickstart and a capability table that links each guide, [#219](https://github.com/Siddhant-K-code/LLMTraceFX/issues/219) |
| N5 | Batched releases on a weekly or milestone cadence | S | **Built**: [releasing.md](releasing.md#cadence) sets a weekly or milestone cadence with patch releases only for regressions and security fixes, and `scripts/release_notes.py` drafts notes grouped by area, [#216](https://github.com/Siddhant-K-code/LLMTraceFX/issues/216) |

Workload pack graders: `needle_at_depth`, a `json_schema` subset and
`tool_call` are built
([#217](https://github.com/Siddhant-K-code/LLMTraceFX/issues/217), the cheapest part of follow-up 19), and a schema keyword outside the
subset is refused when the pack loads rather than skipped. For `tool_call`
the API collector now sends `tools`, assembles the streamed `tool_calls`
deltas and records them in `api_evidence.json`; the grader checks the first
call's name, its arguments against the tool's schema, and the expected
argument values. It runs only through `workloads run-api`, since the local MLX
collector returns text. Each grader must only read the answer; graders that
run code stay out of packs.

### Next: the auditing features

| # | Item | Size | Notes | Issue |
| --- | --- | --- | --- | --- |
| X1 | `verify-provider` for OpenAI-compatible APIs | M to L | **Built**, see [`docs/verify-provider.md`](verify-provider.md): `verify-provider run` sends the matrix rows to a reference and to candidates with sampling pinned once for all, interleaved and resumable, behind a worst-case cost bound. `report` pairs the answers row by row and gives a Newcombe interval and a TOST verdict (`equivalent_within_margin`, `degraded`, `exceeds_reference`, `inconclusive` with the pairs needed, or `unsupported`; an exact sign test must agree with the two directional verdicts) for pass rate, request success, truncation, tool-call trigger and tool-call schema validity, plus prompt-token agreement, the finish reason mix, the HTTP status of each failed request, and the paired pass table per workload category. `report --tokenizer` sets each provider's `prompt_tokens` beside a local count through the model's `tokenizer.json` and chat template, rendered in Jinja's sandbox as transformers renders it, and labels the difference as matching, a constant offset or varying. Each provider's summary tallies the `system_fingerprint`, the upstream host a router names in `provider`, and Azure's `x-ms-region` header, which `collect-api` now records in `api_evidence.json` and `export otlp` carries as `openai.response.system_fingerprint` and `llmtracefx.api.response_provider`. `commit` splits the workloads, before the run, into a public and a private share with a salt the auditor keeps and writes a SHA-256 commitment to publish; `report --salt-file` checks the salt against it and gives each candidate a permutation test, over the choices of private workloads, of whether it did better against the reference on the public share. It detects change; it never claims to prove which model served a request | [#220](https://github.com/Siddhant-K-code/LLMTraceFX/issues/220) |
| X2 | Paired A/B verdicts in `compare`, with a config-confound pre-check (chunked prefill, prefix caching, block size, KV dtype) | M | **Built.** **Part 1** as `compare-ab` (see [Paired A/B](compare.md#paired-ab)): the collectors record the exact settings they hash as `command.config`, and `compare-ab --a DIR... --b DIR... --vary NAME` pairs runs by task, checks every recorded field and config leaf for an undeclared difference (`clean`, `unvaried`, `unverifiable` or `confounded`), then gives an exact sign-test verdict for pass rate, total latency and time to first token. **Part 2 built:** `workloads run-api --engine-probe vllm|sglang` records allowlisted server settings (vLLM's `vllm:cache_config_info` labels, SGLang's `/server_info`) and `--engine-config` declares the rest; `compare-ab` checks them as `engine.<setting>` and returns `unverifiable` when only some runs were captured. **Part 3a built:** `workloads run-api --top-logprobs K` records per-token logprobs in `api_evidence.json`. **Part 3b built:** `compare-ab` compares them over the positions both sides share a context for: top-1 agreement, a lower bound on per-token KL, first divergence at 16, 64 and 256 tokens, and a noise-floor sign test (`departs` when B sits further from A's first run than A's own repeat does). **Part 4 built:** `compare-ab --speculative` tests draft acceptance rate and time per output token on the same runs and flags `speedup`, `acceptance_with_slowdown`, `acceptance_without_speedup` (the interval rules out a `--min-speedup` gain) or `speedup_not_established`. **Part 5 built:** `compare-ab --kv-cache` orders each unit's runs by start time and tests time to first token on the first sight and on the repeats (matched by position) apart, plus the cached share of the prompt on the repeats with tied units kept; SGLang HiCache tiers (device, host, storage) are summed per side for KV offload. Config alone moved median TTFT up to 64x between vLLM and SGLang in [arXiv:2611.05991](https://arxiv.org/abs/2611.05991) | [#224](https://github.com/Siddhant-K-code/LLMTraceFX/issues/224) |
| X3 | Silent-behavior auditor for Ollama, LM Studio and mlx-lm | M | Cached token counts, TTFT ratio and a context-length needle. Finding type: feature claimed, effect not observed. **Built**, see [`docs/engine-audit.md`](engine-audit.md): `audit-engine` checks the loaded context against the request, prompt-cache reuse by the client's warm/cold TTFT with the server's cached count as a cross-check, and whether a prompt that fits is evaluated whole and one that does not is refused, with prompts sized from the engine's own token counts. **Part 1** covers Ollama (`/api/ps`, `/api/show`); on Ollama 0.35.1 an over-long prompt is cut to about half the context with HTTP 200. **Part 2** adds mlx-lm, which has no context limit, so only the prompt cache is audited, and LM Studio, whose loaded context comes from `/api/v1/models` and which reports no cached tokens, so its prompt cache is judged by timing alone. LM Studio was built from its docs and bug tracker, not run live | [#222](https://github.com/Siddhant-K-code/LLMTraceFX/issues/222) |
| X4 | Stream-conformance fixture corpus applied to the importers | S to M | **Built**: `import` runs four whole-run rules (`request-count-mismatch`, `first-token-after-end`, `warmup-prompt-reuse`, `timestamps-out-of-order`); a tripped rule marks the artifact `inconclusive` and `gate` leaves it out. `collect-api` runs three stream rules (`reasoning-in-content`, `buffered-stream`, `tool-call-in-content`) against a 21-case SSE corpus, and `compare` leaves out the time to first content of a run that trips a timing rule. The collector speaks HTTP/1.1 only, so HTTP/2 framing is out of scope; the corpus covers split, coalesced and buffered reads instead. `sweep-api` and `replay run` apply the stream rules per request, withhold the timings a tripped rule makes wrong (so goodput reports bounds) and count the rules per point | [#221](https://github.com/Siddhant-K-code/LLMTraceFX/issues/221) |
| X5 | `--session-header` and `--cache-salt`, a per-turn cached-token curve and a prefix-stability lint | S | **Built**: `replay run` sends both flags and records `tokens.cached_by_turn`; `replay lint-prefix` checks `otel-genai` traces with captured content and fails only on breaks from timestamps, ids or reordered tools | [#223](https://github.com/Siddhant-K-code/LLMTraceFX/issues/223) |

### Later

| # | Item | Size | Issue |
| --- | --- | --- | --- |
| L1 | Apple `powermetrics` prefill and decode energy, thermal state per run (`inconclusive` when it changes), and mlx-lm server support | S to M | [#228](https://github.com/Siddhant-K-code/LLMTraceFX/issues/228) |
| L2 | Hash-bound result bundle export from `import vllm-bench` and `import aiperf`, for the BYOG RFC. **Built**, see [Result bundles](importers.md#result-bundles): `export bundle` packs the import with its source files, an environment manifest and the benchmark command into a directory or deterministic tarball whose id is the sha256 of its manifest, and refuses unless importing the sources again reproduces the artifact; `verify bundle` re-checks every hash and the re-import offline, refuses on any mismatch and names the exporting version when the import mapping has changed | M | [#225](https://github.com/Siddhant-K-code/LLMTraceFX/issues/225) |
| L3 | Ollama Prometheus or OTLP exporter sidecar. **Built**, see [`docs/ollama-exporter.md`](ollama-exporter.md): `ollama-exporter` forwards every request to one Ollama server unchanged and serves Ollama's own done-chunk timers and token counts as `provider_reported` histograms and counters by route, model and `done_reason` on `/metrics`, with the proxy's time to the first streamed chunk as `measured_wall_clock`, request and failure counts by reason, and an optional OTLP/HTTP JSON push. It counts only requests sent through it, listens on loopback unless `--allow-remote` is given, and uses only the standard library. Tested live against Ollama 0.35.1 | S | [#227](https://github.com/Siddhant-K-code/LLMTraceFX/issues/227) |
| L4 | Scheduled drift runner on top of X1, with change-point detection and multiple-comparison correction. **Built**, see [`docs/verify-provider.md`](verify-provider.md#drift): `verify-provider drift` compares each provider with itself in a baseline run and calls a change only when the interval clears the margin and an exact sign test agrees, with alpha split across directions and providers; `verify-provider changepoint` tests the pass counts of every run since for one lasting change, by a permutation test on the standardised CUSUM statistic; [`examples/workflows/verify-provider-drift.yml`](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/examples/workflows/verify-provider-drift.yml) runs both weekly under a cost cap and opens an issue | M | [#226](https://github.com/Siddhant-K-code/LLMTraceFX/issues/226) |
| L5 | Importers for the vendor verifier outputs above, labelled imported | S each | [#230](https://github.com/Siddhant-K-code/LLMTraceFX/issues/230) |

### Consolidation

Tracked in [#229](https://github.com/Siddhant-K-code/LLMTraceFX/issues/229).

- Decide per command whether `tune`, `compare` and `gate` can accept sweep
  artifacts. `compare` and `gate` refuse them today.
- One `artifacts inspect` and `artifacts validate` command across the schemas.
- Consistent flags (`--output-dir` against `--output`, `--run-id` against
  `--model-id`).
- Split the largest modules: `llmtracefx/cache_audit/real_mlx.py`,
  `llmtracefx/optimizer/collectors/openai_api.py`,
  `llmtracefx/optimizer/cli.py` and `llmtracefx/vllm_kv_truth/lifecycle.py`.
- Shared percentile, provenance and SSE helpers.

### Do not build

- Kernel or roofline profiling.
- A full agent evaluation harness. LLMTraceFX verifies; it is not an eval
  framework.
- Any claim to prove which model a hosted endpoint serves. Only attestation
  can do that.
- Composite energy and quality scores.
- vLLM per-iteration log parsing.
