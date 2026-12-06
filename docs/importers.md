# Import results from other benchmark tools

`import` converts results you already have into an
`llmtracefx.imported_benchmark` artifact, without rerunning:

```bash
uv run llmtracefx-optimizer import vllm-bench vllm-result.json --output runs/base-0.json
uv run llmtracefx-optimizer import aiperf profile_export_aiperf.json --output runs/base-0.json
uv run llmtracefx-optimizer import guidellm benchmarks.json --benchmark 0 --output runs/base-0.json
uv run llmtracefx-optimizer import sglang-bench result.jsonl --output runs/base-0.json
uv run llmtracefx-optimizer import trtllm-bench report.json --concurrency 8 --output runs/base-0.json
uv run llmtracefx-optimizer import llama-bench bench.jsonl --benchmark 1 --output runs/base-0.json
```

`vllm-bench` reads the file written by `vllm bench serve --save-result`.
`aiperf` reads `profile_export_aiperf.json` (schema 1.0 to 1.7). The artifact
records the source tool, its version if the file has one, and the sha256 of the
source file. Statistics the tool computed, such as `p99_ttft_ms`, are labelled
`imported_derived`, and counts it reported are labelled `imported_reported`.
They are not LLMTraceFX measurements. When `vllm bench serve` wrote
`spec_decode_*` keys, they go to a separate `speculative` section with their
units (`acceptance_rate` stays a percent, per-position rates are fractions of
drafts). vLLM scraped those from the server's counters, so they cover every
request the server handled during the run, and `gate` does not compare them.
Without the keys the section says `not_reported`. See
[`vllm/benchmarks/serve.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/benchmarks/serve.py#L1136-L1181).
When the server ran with `--enable-per-request-metrics` and the benchmark with
`--save-detailed`, the file also holds `server_ttfts` and `server_queue_times`,
one value per request in seconds
([`serve.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/benchmarks/serve.py#L396-L408)).
LLMTraceFX converts them to `server_ttft_ms` and `server_queue_time_ms` with
mean, min, nearest-rank p50 to p99 and max, labelled `derived` with
`sample_provenance: server_reported`. Server TTFT runs from scheduling to the
first token, so it leaves out queue time and the network and is not the
client `ttft_ms`. `gate --metric server_ttft_ms.p99` uses a run only when every
completed request has a server value. Missing fields are omitted and listed,
never guessed. Malformed files, unsupported AIPerf schemas, cancelled or
incomplete runs, runs mixing models or phases, and multi-document
`--append-result` files are refused with exit code 2. Without `--output` the
artifact is written to stdout.

AIPerf also writes one record per request to `profile_export.jsonl` when run
with `--export-level records`. Pass it with `--records` and LLMTraceFX computes
the statistics itself instead of copying AIPerf's:

```bash
uv run llmtracefx-optimizer import aiperf profile_export_aiperf.json \
  --records profile_export.jsonl --slo-ttft-ms 500 --slo-tpot-ms 50 \
  --output runs/base-0.json
```

The artifact's tool is `aiperf-records`. Percentiles are nearest rank over
successful profiling records, with warmup and failed records left out, and
each carries its sample count and a distribution-free 95% interval when there
are enough records (the method `sweep-api` uses). Throughput is computed over
the records' own time window. With `--slo-*-ms` targets it also writes
`goodput` and `goodput_fraction`, where failed requests count as missed. These
values are labelled `derived`. The summary file is still required, because
the records name no model, endpoint, load or AIPerf version; it is checked the
same way and recorded with its sha256 as the companion. The import is refused
when the records span more than one profiling phase, repeat a request id, have
a field with the wrong type or unit, or do not add up to the summary's request
counts and token totals. Goodput is refused when a successful record lacks a
value for a target, for example TTFT from a non-streaming run. Each input file
may be at most 64 MiB.

`guidellm` reads a GuideLLM `benchmarks.json` report, version 1 (GuideLLM 0.5
and 0.6) or version 2 (0.7 and later). Other versions, and reports from 0.4 or
earlier, are refused. A report can hold several benchmarks (a sweep or several
rates); pick one with `--benchmark INDEX`, counted from 0. Without it, a report
with more than one benchmark is refused and the benchmarks are listed. Only the
successful requests' statistics are read: latency metrics such as
`time_to_first_token_ms` and `request_latency` keep GuideLLM's mean, median,
std, min, max and percentiles, and rates such as `requests_per_second` keep only
the mean, because GuideLLM's rate percentiles are instantaneous rates between
events. GuideLLM weights `inter_token_latency_ms` and `time_per_output_token_ms`
by output tokens, so they are not directly comparable with vLLM bench or
AIPerf. Errored and incomplete counts are kept; runs with errored requests are
not used by `gate`. A sweep benchmark and a single run with the same limits and
the same API route and streaming mode compare; version 1 reports get GuideLLM's
defaults for settings they leave out, and a run whose settings cannot be
resolved is not used by `gate`. Prompt and output text, endpoint URLs and API keys are never
copied.

`sglang-bench` reads the JSONL file that `python -m sglang.benchmark.serving`
(`sglang.bench_serving` in older releases) writes (`--output-file`, or a name
built from the backend and date). It
appends one line per run, so a file with several lines is refused unless
`--benchmark INDEX` picks one, counted from 0; write each run to its own file
if you want to gate them. The model comes from the saved `server_info`, so
files from servers other than SGLang, where `server_info` is null, are
refused, as are embedding benchmarks and runs where no request completed.
Latency statistics (`e2e_latency_ms`, `ttft_ms`, `tpot_ms`, `itl_ms`) and
throughputs are copied as `imported_derived`
([`serving.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py#L1864-L1931)). bench_serving does not
write a failed count. With `--output-details` it writes one `errors` entry per
request sent, so LLMTraceFX records `requests_sent` and counts
`failed_requests` as entries minus completed, labelled `derived`
([`serving.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py#L1954-L1975)). Without
`--output-details` both are unknown and `gate` does not use the run. When no
inter-token gap was recorded (`--disable-stream`, or one chunk per response),
TTFT is the whole response time and TPOT is 0 or slightly negative, so
`ttft_ms`, `tpot_ms` and `itl_ms` are left out and the streaming mode is unknown. Multi-turn runs record 0 input
tokens ([`serving.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/benchmark/serving.py#L1676)), so the input token
total and input throughputs are left out and the run is not used by `gate`.
Goodput SLO targets are part of the load, so runs with different
`--goodput` settings never compare, on any metric. The model id is the
served model name, or the model path when there is none. The launch command,
API key, other server settings, prompts and outputs are never copied. Checked against SGLang
[`b6d4389`](https://github.com/sgl-project/sglang/tree/b6d4389a77970e31817536c3e182256fae6a6f73)
(v0.5.23).

`trtllm-bench` reads the file `trtllm-bench throughput` or `latency` writes
with `--report_json`
([`reporting.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/dataclasses/reporting.py#L433-L645)).
The report does not record `--concurrency`, so pass the value the run used
with `--concurrency N` (0 or less for unlimited). If the run did not set it,
the default applies: pass 0 for `throughput` (default -1,
[`throughput.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/throughput.py#L249-L255)) and 1 for
`latency` (default 1,
[`low_latency.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/low_latency.py#L171-L177)). Without it the concurrency
is unresolved and `gate` does not use the file, and a value below the
report's measured average of concurrent requests is refused. Statistics are
copied as `imported_derived` in the units trtllm-bench writes:
`request_latency_ms` and, for streamed runs only, `ttft_ms`, `tpot_ms` and
`generation_throughput_per_user`, each with p50, p90, p95, p99, minimum,
maximum and average, plus `request_throughput`, `output_throughput`,
`total_token_throughput`, `output_throughput_per_gpu` and
`batch_full_output_throughput`. pN is the value at sorted index
`int(n * N / 100)`, so p99 is the maximum for 100 or fewer requests
([`statistics.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/dataclasses/statistics.py#L103-L135)).
trtllm-bench writes no report when a request fails
([`asynchronous.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/utils/asynchronous.py#L235-L246)), so
`failed_requests` is 0, labelled `derived`. The token totals are the reported
per-request averages times the request count, also `derived`. The load is the
declared concurrency and the dataset's request count and input and output
length minimum, maximum and average. When fewer requests completed than the
dataset held, `--duration` stopped the run
([`throughput.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/bench/benchmark/throughput.py#L192-L198)); the report does
not record the duration, so `gate` does not use the run. Engine and parallel
settings and the GPU name are kept as run metadata and do not block a
comparison. A multi-turn request counts once, covering all its turns. Checked
against TensorRT-LLM [`e6ecd28`](https://github.com/NVIDIA/TensorRT-LLM/tree/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8).

`llama-bench` reads the file llama.cpp `llama-bench -o json` or `-o jsonl`
writes
([`llama-bench.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L1802-L1851)).
Each test (for example `pp512` or `tg128`) is one set of settings repeated
`-r` times on one sequence, and a file usually holds several, so pick one with
`--benchmark INDEX`, counted from 0. The refusal lists the tests and the
settings that differ between them. `tokens_per_second` is the mean (`avg_ts`)
and, with 2 or more repetitions, the sample standard deviation (`stddev_ts`)
of the per-repetition rates, `(n_prompt + n_gen) / time`, so it is not total
tokens over total time
([`llama-bench.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L1563-L1577)).
`repetition_time_ms` is `avg_ns` divided by 1e6. Both are `imported_derived`.
`stddev_ns` is not imported because llama-bench computes it in unsigned
integers that overflow for long repetitions
([`llama-bench.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L102-L118)).
The importer checks `avg_ns`, `avg_ts`, `stddev_ts` and every `samples_ts`
value against `samples_ns` and refuses a file where they disagree. llama-bench exits without
writing a test when a repetition fails
([`llama-bench.cpp`](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/llama-bench/llama-bench.cpp#L2508-L2534)),
so `failed_requests` is 0, labelled `derived`. Repetitions count as
completed requests, and the token totals are `n_prompt` and `n_gen` times the
repetition count, also `derived`. The load is `n_prompt`, `n_gen`, `n_depth`
and the repetition count. The model id is the model file name without its
directory plus llama.cpp's model type. The llama.cpp build, thread, batch,
offload, KV cache and flash attention settings and the CPU and GPU names are
run metadata and do not block a comparison, so `gate` can compare two builds
or two settings on the same test. The file does not record warmup, `--numa`,
`--prio` or `--delay`. Checked against llama.cpp
[`f8caa5e`](https://github.com/ggml-org/llama.cpp/tree/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d) (b12535).

`vllm-otlp` reads the OTLP/JSON trace file the OpenTelemetry Collector file
exporter writes when vLLM runs with `--otlp-traces-endpoint`:

```bash
uv run llmtracefx-optimizer import vllm-otlp traces.jsonl \
  --model meta-llama/Llama-3.1-8B-Instruct --output runs/base-0.json
```

It maps the `llm_request` spans (instrumentation scope `vllm.tracing.otel`)
that vLLM writes once per finished sequence, checked against
[`output_processor.py`](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/engine/output_processor.py#L944-L1004)
at v0.34.0. The `gen_ai.latency.*` seconds become `ttft_ms`, `e2e_ms`,
`queue_time_ms`, `prefill_time_ms`, `decode_time_ms` and `inference_time_ms`
with mean, min, nearest-rank p50 to p99 and max, labelled `derived` with
`sample_provenance: measured_native`, because vLLM timed each value. Other
spans are counted and ignored. A request whose value is missing, negative, not
a number, or a 0 that vLLM also writes when it recorded nothing is left out of
that metric, and `unresolved` says why. A span with no output token, such as
an engine abort or error, keeps only its `e2e_ms` and `queue_time_ms`, because
vLLM then times its first token at the abort or error. With `n > 1` vLLM writes
one span per sequence under the same `gen_ai.request.id`, so
`completed_requests` counts sequences and the input token total is left
unresolved. The span does not name the model, so
`--model` is required, and it does not record the finish reason, so the failed
count stays unresolved and `gate` does not use these files.

`sglang-otlp` reads the same kind of file from SGLang run with
`--enable-trace --otlp-traces-endpoint`:

```bash
uv run llmtracefx-optimizer import sglang-otlp traces.jsonl \
  --first-token-timed --output runs/base-0.json
```

It maps the request root spans, named ` Req <rid>` with attribute `module`
`sglang::request` and instrumentation scope `sglang server`, checked against
[`trace.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/observability/trace.py#L574-L607),
[`req_time_stats.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/observability/req_time_stats.py#L592-L619) and
[`tokenizer_manager.py`](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/managers/tokenizer_manager.py#L4267-L4335) at
v0.5.23. The `gen_ai.latency.*` seconds become `ttft_ms`, `e2e_ms`,
`prefill_time_ms`, `decode_time_ms` and `inference_time_ms`, labelled like
`vllm-otlp`. SGLang writes no queue time; its prefill and inference times
include the scheduler queue wait. Without `--enable-metrics`, SGLang times a
non-streaming request's first token when its first output batch arrives, up
to 50 tokens late, and the span does not show which case applies. So
`ttft_ms`, `prefill_time_ms` and `decode_time_ms` are left unresolved unless
you pass `--first-token-timed`, which confirms that every client streamed or
the server ran with `--enable-metrics`. Spans whose
`gen_ai.response.finish_reasons` holds `abort` are counted in
`run.failed_request_spans` and left out of the metrics. A request SGLang
rejects before dispatch, such as an over-long prompt, ends no span, so
`failed_requests` stays unresolved and `gate` does not use these files. Spans
without a finish reason and all spans of `n > 1` requests (SGLang traces a
prefix-cache warmup for those that looks like a sample) are listed there too.
A span with no output token keeps only `e2e_ms` and `inference_time_ms`.
The model comes from `gen_ai.response.model`; `--model` fills it in when no
span names it and is refused if it differs. Spans from a
prefill or decode server of a disaggregated deployment are not mapped.

`trtllm-otlp` reads the same kind of file from `trtllm-serve` run with
`--otlp_traces_endpoint` and `return_perf_metrics: true` (or
`perf_metrics_output_dir`) in the engine configuration. Without perf metrics
TensorRT-LLM writes no spans.

```bash
uv run llmtracefx-optimizer import trtllm-otlp traces.jsonl \
  --model meta-llama/Llama-3.1-8B-Instruct --output runs/base-0.json
```

It maps the `llm_request` spans (instrumentation scope `trt.llm`) that
TensorRT-LLM writes once per finished request, checked against
[`result.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/executor/result.py#L940-L1041)
at 1.4.0rc5. The `gen_ai.latency.*` seconds become `ttft_ms`, `e2e_ms` and
`queue_time_ms`, labelled like `vllm-otlp`; the span has no prefill, decode or
inference time. A value of -1 (TensorRT-LLM had none) or a TTFT or e2e of 0
is left out and listed in `unresolved`; a queue time of 0 is kept, because
TensorRT-LLM writes it for a request scheduled at once. Spans that finished
with `cancelled` or `timeout` are counted in `run.failed_request_spans`, but a
request that failed without perf metrics writes no span, so `failed_requests`
stays unresolved and `gate` does not use these files. Spans without a finish
reason, `n > 1` spans (they mix the candidates' values) and spans that show a
disaggregated deployment (`not_finished`, `length` with `max_tokens` 1 as a
context server ends, or a nonzero `gen_ai.latency.kv_cache_transfer_time`)
are listed there too. Beam search writes one span per beam with the same
`gen_ai.request.id`, so spans that share a request id are skipped as well.
The span names neither the server role nor `best_of`, so import the trace of
an aggregated server, and note that with sampling and `best_of` above `n` a
span holds the candidate that finished the request. The span does not name
the model, so `--model` is required.

Every import also runs conformance rules: checks across the whole run for a
file whose fields are each well formed but that cannot describe what the tool
claims to have measured. A rule that trips does not refuse the import. The
artifact gets a `conformance` section with status `inconclusive` and the
rule's message, `import` prints it, and `gate` leaves the run out. A rule
runs only when the file states what it needs; the section lists the rules
that ran (`pass` when none tripped, `not_checked` when none applied).
Artifacts written before the rules existed have no section and are read as
before.

| Rule | Tools | Trips when | Upstream report |
| --- | --- | --- | --- |
| `request-count-mismatch` | `vllm-bench`, `aiperf`, `aiperf-records`, `guidellm` | completed, failed and incomplete requests do not add up to the request count the run declares (AIPerf's profiling `requests` or `request_count`), or add up to more than a cap (vLLM's `num_prompts`, GuideLLM's `max_requests`; a dataset shorter than the cap ends those runs early). Runs that a duration, session count, fixed schedule, trace dataset or warmup and cooldown window could stop early are not checked | [kubernetes-sigs/inference-perf#913](https://github.com/kubernetes-sigs/inference-perf/issues/913) |
| `first-token-after-end` | `vllm-bench`, `sglang-bench`, `trtllm-bench`, `guidellm`, `aiperf`, `aiperf-records` | a TTFT statistic is later than the same end-to-end latency statistic, beyond 0.1% plus 1 ms of rounding. When TTFT may cover fewer requests than latency (GuideLLM, AIPerf summaries) only the maximums are compared; `aiperf-records` checks each record | |
| `warmup-prompt-reuse` | `aiperf-records` | a profiling record re-sends a warmup record's `conversation_id`, so the server's prefix cache already holds the prompt. Checked when every record has a `conversation_id` and there is a warmup phase | [ai-dynamo/aiperf#1656](https://github.com/ai-dynamo/aiperf/issues/1656) |
| `timestamps-out-of-order` | `aiperf-records` | a successful profiling record's `request_ack_ns` is before its `request_start_ns` or after its `request_end_ns` | |

The cases under
[`tests/optimizer/fixtures/conformance`](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/tests/optimizer/fixtures/conformance/cases.json)
pair each rule with a file that trips it and clean files that do not, so
another harness can run the same corpus against its own parser.

Imported artifacts work with `gate` only. Gate N baseline imports against N
candidate imports from the same tool, model, endpoint and load, naming a metric
and statistic:

```bash
uv run llmtracefx-optimizer gate --baseline runs/base --candidate runs/head \
  --metric ttft_ms.p99
```

The metric names differ per tool: `ttft_ms.p99` for vLLM bench,
`time_to_first_token.p99` for AIPerf, `time_to_first_token_ms.p99` for
GuideLLM, `ttft_ms.p99` for SGLang, `request_latency_ms.p99` or
`ttft_ms.p99` for trtllm-bench and `tokens_per_second.mean` for llama-bench.

Runs are comparable only when their total input tokens match, and for latency
metrics their total output tokens too. Use a fixed dataset and seed, and for
vLLM pass `--ignore-eos` so every run generates the same number of tokens.
Otherwise the gate reports inconclusive. Runs with failed requests are not
used, except for `goodput` and `goodput_fraction` from `--records` imports,
which count failures as misses. Goodput runs are matched on SLO targets and
the number of requests sent instead of token totals, because token totals
leave failed requests out.

They cannot be used with `compare` (no per-prompt hashes or correctness
results), mixed with LLMTraceFX records, or gated across tools. AIPerf summary
imports and `--records` imports count as different tools. See
[`docs/ecosystem-gap-analysis.md`](ecosystem-gap-analysis.md) for the
full mapping and refusal rules.

## Vendor verifier results

`import k2-vendor-verifier` reads the `results.jsonl` (and optionally
`summary.json`) MoonshotAI's K2-Vendor-Verifier writes, into an
`llmtracefx.imported_provider_check` artifact. `gate` refuses it, because
LLMTraceFX did not measure it; `verify-provider report --imported` prints it
beside a report. See
[Imported vendor verifier results](verify-provider.md#imported-vendor-verifier-results).

## Result bundles

`export bundle` packs a `vllm-bench` or `aiperf` import with the files it was
imported from, so a reviewer can check a number in a pull request offline,
without rerunning the benchmark. `verify bundle` re-checks it:

```bash
uv run llmtracefx-optimizer manifest --output env.json   # on the benchmark host
uv run llmtracefx-optimizer import vllm-bench vllm-result.json --output run.json
uv run llmtracefx-optimizer export bundle --imported run.json \
  --source vllm-result.json --environment env.json --output run.tar.gz \
  -- vllm bench serve --model Qwen/Qwen3-8B --num-prompts 200 --save-result
uv run llmtracefx-optimizer verify bundle run.tar.gz --expect sha256:<id>
```

For an AIPerf `--records` import pass the summary as `--source` and the
records file as `--records`. An output ending in `.tar.gz` or `.tgz` is
written as one deterministic tarball; any other path is written as a
directory. Neither is ever overwritten. A bundle holds:

| Path | Holds |
| --- | --- |
| `manifest.json` | path, size and sha256 of every other file |
| `bundle.json` | the exporting version, the input hashes, the `import` command that rebuilds `imported.json`, where `environment.json` came from, and the benchmark command if given |
| `imported.json` | the imported artifact, byte for byte |
| `environment.json` | an environment manifest |
| `inputs/` | the source file (for `--records` imports, the summary and the records) |

The bundle id is `sha256:` over the bytes of `manifest.json`, which is
written in one canonical form, so a directory and a tarball of the same run
share an id. The id depends only on the bundled files, so the same import
exported with the same `--environment` file gets the same id. Without
`--environment`, `export bundle` collects an environment manifest on the
exporting machine, which records when it was collected, so each export gets
a new id.

`export bundle` refuses unless each input is the file `imported.json`
records by sha256, and unless importing the inputs again with the installed
LLMTraceFX gives `imported.json` exactly, apart from the importer version.
`verify bundle` refuses, with exit code 2, on any of:

- a file missing, unlisted, of another size or hash, a symlink, or outside
  the paths above, or a `manifest.json` not in canonical form
- a tarball that is not the exact tar stream `export bundle` writes for its
  files, such as one with data after the last file, which tar tools may
  unpack although Python's reader stops before it
- a JSON file that repeats a key, which parsers resolve differently
- an input that is not the file `imported.json` records
- a `bundle.json` that does not describe `imported.json`
- an `imported.json` that importing the inputs again does not reproduce,
  naming the first field that differs. Provenance labels are part of the
  comparison, so a statistic relabelled from `imported_derived` to
  `measured_native` is refused
- an id other than `--expect`

When the import mapping changed between the exporting version and the
installed one, the refusal names the exporting version and the command that
checks the bundle with it, for example
`uvx --from llmtracefx==1.66.0 llmtracefx-optimizer verify bundle run.tar.gz`.
The version must be a plain version number, and every string printed from a
bundle has its control characters escaped.

A bundle shows that its files are intact and that `imported.json` is what
the inputs give. It is not signed, so it does not show who made it or that
the benchmark ran: anyone can build a consistent bundle around any file.
Publish the id where the reader trusts the author, such as the pull request,
and check it with `--expect`. Nor does it check the environment or the
command. `environment.json` is labelled `supplied` when given with
`--environment`, or `export_host` when `export bundle` collected it from the
exporting machine, which need not be the benchmark host. The benchmark
command is whatever follows `--`, labelled `user_supplied` and not checked;
values of flags such as `--api-key` are redacted. Put it after `--`: before
it, the optimizer refuses a credential flag outright.
