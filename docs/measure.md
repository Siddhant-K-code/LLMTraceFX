# Measure

The commands for each collector, and what each one can and cannot
observe. [Evidence, collection and export](evidence.md) describes the
record they write.

## Prerequisites by path

| Path | Requirements | Install or check |
| --- | --- | --- |
| Offline planning and report inspection | Python 3.11+ and `uv` | `uv sync --locked` |
| Local MLX collection | macOS on arm64, MLX, MLX-LM, and an existing local model directory | `uv sync --locked --extra mlx` |
| Metal and `xctrace` | macOS, full Xcode command-line tools, and a locally available Instruments template | `uv run llmtracefx-optimizer instruments capability` |
| NVIDIA GPU energy | Linux or Windows with an NVIDIA driver, and the optional `nvml` extra | `uv sync --locked --extra nvml`, then `uv run llmtracefx-optimizer gpu-energy capability` |
| AMD GPU energy | Linux bare metal with ROCm and its `amdsmi` Python package | `uv pip install /opt/rocm/share/amd_smi`, then `uv run llmtracefx-optimizer gpu-energy capability --source amdsmi` |
| Hosted API collection | An HTTPS OpenAI-compatible endpoint and a provider key stored in an environment variable | Use `collect-api --dry-run` before making a request |
| Modal planning | No Modal account or SDK is required | `uv run llmtracefx-deploy plan --help` |
| Modal execution | An approved plan, current price inputs, Modal account and auth, optional `modal` extra, proxy auth token, pinned model revision, and pinned serving image | `uv sync --locked --extra modal` (the constraint is still `>=1.0.5`, but the lock now resolves `modal==1.6.4`) |
| Modal L4 crossover execution | Currently refused: the sealed design is infeasible on an L4. Would otherwise need a signed authorization, cleared credential-exposure attestation, fresh rate receipt, run-bound signed headroom, and the exactly pinned SDK | `uv sync --locked --extra modal-l4-execute` (installs `modal==1.6.4`) |

Hosted API requests, Modal staging, deployment, health checks, and inference can
incur provider charges. None runs from the
[Quickstart](https://github.com/Siddhant-K-code/LLMTraceFX#quickstart) or from
`llmtracefx-deploy recipe`, `budget`, or `plan`.

## Local MLX

```bash
uv run llmtracefx-optimizer collect-mlx \
  --run-id local-baseline \
  --model-path /existing/local/mlx/model \
  --model-id organization/model \
  --model-revision <pinned-revision> \
  --prompt-file examples/optimizer/mlx-smoke-prompt.txt \
  --output-dir output/local-baseline \
  --max-tokens 64 \
  --seed 0
```

The model path must already exist. Generic external draft-model speculation is
available through `--draft-model-path`; it is labelled `draft-model`, not
native MTP.

## OpenAI-compatible API

Start with `--dry-run`. For a real request, load the key without putting it in
the command line or shell history, then remove `--dry-run`. This Bash example
uses a silent prompt:

```bash
read -rsp "Provider API key: " PROVIDER_API_KEY
printf "\n"
export PROVIDER_API_KEY

uv run llmtracefx-optimizer collect-api \
  --run-id hosted-baseline \
  --provider provider-name \
  --endpoint https://provider.example/v1/chat/completions \
  --model-id provider-model-id \
  --prompt-file examples/optimizer/api-smoke-prompt.txt \
  --output-dir output/hosted-baseline \
  --api-key-env PROVIDER_API_KEY \
  --max-output-tokens 64

unset PROVIDER_API_KEY
```

The key value is accepted only through the named environment variable. A
credential manager or shell integration is preferable for repeated use. Check
the provider's current prices and data-handling terms before sending a request.

The article
[What your TTFT benchmark is really measuring](https://siddhantkhare.com/writing/ttft-http-client)
is a practical methods example. It explains why client buffering, empty SSE
events, hidden reasoning, and truncated streams change what a time-to-first-
token number means.

### Server-side view of the same request

When you run the server yourself, add `--server-metrics-url` to see what the
engine recorded for the request:

```bash
uv run llmtracefx-optimizer collect-api \
  --run-id local-vllm \
  --provider vllm \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model-id my-model \
  --prompt-file examples/optimizer/api-smoke-prompt.txt \
  --output-dir output/local-vllm \
  --api-key-env VLLM_API_KEY \
  --server-metrics-url http://127.0.0.1:8000/metrics
```

`server_metrics_evidence.json` is written next to the record. Its highlights
appear only when the server's request counter rose by exactly one and nothing
was queued or running when the window opened. llama.cpp exposes no request
counter, so its windows are `unverifiable` unless you pass
`--server-metrics-assume-isolated`. That records the result as
`operator_asserted`, not as a measurement. For other workflows, use
`server-metrics snapshot` before and after, then `server-metrics diff
--expected-requests N`. It exits 2 when the window cannot be attributed.

The evidence also has a `speculative` block built from the server's
speculative decoding counters (vLLM `vllm:spec_decode_*`, SGLang
`sglang:spec_verify_calls_total`, llama.cpp `llamacpp:spec_decode_*`,
TensorRT-LLM `trtllm_spec_decode_num_{draft,accepted}_tokens_total`). Its
`status` is `measured`, `no_drafts` (the counters exist but did not move),
`not_exported`, `withheld` (the window is not attributable) or `unsupported`
(the runtime profile names no such counters). Only `measured` carries values:

| Field | Provenance | How |
| --- | --- | --- |
| `counters.verify_steps`, `.draft_tokens`, `.accepted_tokens`, `.emitted_tokens` | `measured_native` | counter delta over the window |
| `acceptance_rate` | `derived` | accepted draft tokens / proposed draft tokens |
| `acceptance_length` | `derived` | 1 + accepted / verification steps, or emitted tokens / verification steps when the server counts no accepted tokens |
| `per_position_acceptance_rate` | `derived` | accepted at each draft position / verification steps (vLLM, llama.cpp) |

Each derived value states its `source` and `basis`, and anything the server's
counters cannot give is listed under `not_derived`. SGLang counts verification
calls but not accepted drafts, so only its acceptance length is derived, and
its `sglang:spec_accept_*` series are last-value gauges that are never
differenced (they are listed under `ignored_gauges`). TensorRT-LLM counts
proposed and accepted drafts but not verification steps, so only its
acceptance rate is derived. It logs them from iteration stats, so they need
`enable_iter_perf_stats: true`. Sources:
[vLLM counters](https://github.com/vllm-project/vllm/blob/1ae1b64807ff6be2a0d3f942dbad0a59a663a02a/vllm/v1/spec_decode/metrics.py#L195-L292),
[SGLang gauges and counters](https://github.com/sgl-project/sglang/blob/b6d4389a77970e31817536c3e182256fae6a6f73/python/sglang/srt/observability/metrics_collector.py#L548-L583),
[llama.cpp counters](https://github.com/ggml-org/llama.cpp/blob/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d/tools/server/server-task.cpp#L1568-L1660),
[TensorRT-LLM counters](https://github.com/NVIDIA/TensorRT-LLM/blob/e6ecd280fd1f77cad6496f81a7194afe29f8d5e8/tensorrt_llm/metrics/collector.py#L550-L567).

`doctor speculative` reads `server_metrics_evidence.json` next to each
speculative record. When every speculative run has `measured` acceptance, the
server's view can overrule the latency comparison: a run whose server ran no
verification step makes the result `inconclusive`, zero accepted drafts is a
`regression`, and a speed-up larger than the acceptance length is
`inconclusive`. Otherwise the latency verdict stands. The report's `basis` is
`server_acceptance` or `client_latency`, and `acceptance` holds the pooled
counters.

Cache counters are split where the engine splits them. `cached_prompt_tokens_by_tier`
carries a `breakdown` by vLLM `source`, SGLang `cache_source`, or TensorRT-LLM
`cache_tier`. vLLM also reports prompt tokens by `source`, external prefix
cache hits, and KV offload load and store bytes and time. Offload falls back
to the deprecated `kv_offload_total_*` counters, split by `transfer_type`,
when the new ones are absent. SGLang HiCache
host and storage counters are repeated on every tensor and pipeline parallel
rank, so they are read from the lowest rank (`delta_one_rank`) with
`ranks_agree` recorded, and host hits count the `kv` pool only. llama.cpp
`prompt_tokens_total` excludes cached tokens, so `prompt_tokens` adds
`prompt_tokens_cached_total`. Builds without that counter report
`computed_prompt_tokens` instead. KV usage gauges (vLLM `kv_cache_usage_perc`,
SGLang `token_usage` and `kv_*_tokens`, TensorRT-LLM KV utilization) are never
diffed. They appear under `kv_usage` as before and after samples for every
window, attributed or not.

`trtllm-serve` serves Prometheus text on `/prometheus/metrics`, not
`/metrics`, and only when the `--config` YAML sets `return_perf_metrics:
true`. Set `enable_iter_perf_stats: true` too for the running and waiting
gauges. Without the request counter the window is `stats_not_enabled`, and
without the gauges it is `unverifiable` unless you pass
`--server-metrics-assume-isolated`. Both are listed under
`attribution.missing_stats`.

An NVIDIA Dynamo frontend (`python -m dynamo.frontend`) serves its request
counters and KV router metrics on `/metrics` of its HTTP port, and each
worker serves the engine's own metrics on `/metrics` of `DYN_SYSTEM_PORT`.
Pass both:

```bash
uv run llmtracefx-optimizer collect-api ... \
  --server-metrics-url http://127.0.0.1:8000/metrics \
  --server-metrics-worker-url http://127.0.0.1:8081/metrics
```

The frontend window is judged on `dynamo_frontend_requests_total`,
`requests_started_total` and `request_duration_seconds`, with
`active_requests` as the in-flight gauge. A changed
`dynamo_frontend_metrics_start_time_seconds` is a restart. The worker window
is diffed with the engine's own profile (vLLM, SGLang or TensorRT-LLM) and
nested under `worker` with its own attribution; `server-metrics diff` takes
the same pair as `--worker-before` and `--worker-after` and exits 2 unless
both windows are attributed. Frontend highlights are TTFT, request duration,
inter-token latency, prompt, output and cached tokens per request, failed
requests by `error_type`, and migrations. With `--router-mode kv` they also
include the router's predicted hit rate, its routing overhead in ms, and the
KV reuse funnel in tokens by `phase`: routed prompt tokens (F0), best
eligible and selected cached prefix (F2, F3) and worker reused tokens (F4).
The three funnel ratios to F0 are `derived` from the `aggregated` and
`prefill` phases, because a disaggregated decode hop routes the prompt again
but reports no reuse. Dynamo counts a missing reuse report as zero, so the F4
ratio is a lower bound and is not reported as the engine's prefix cache hit
rate; that comes from the worker window. A frontend started with
`--metrics-prefix` or `DYN_METRICS_PREFIX` is detected and reported as
`stats_not_enabled`. The worker URL is only taken by `collect-api` and
`server-metrics diff`; sweeps and replay scrape the frontend alone. See
[`docs/ecosystem-gap-analysis.md`](ecosystem-gap-analysis.md#server-metrics)
for the pinned upstream sources.

### Server numbers in the response

vLLM (`--enable-per-request-metrics`), SGLang and TensorRT-LLM can return
their own queue time, TTFT and speculative decoding counts inside each
response. `collect-api`, `sweep-api` and `replay run` record them as
`provider_reported` under `server_reported` and in `server_*` row fields,
next to the client's timing and never in place of it. SGLang needs
`--sglang-return-details` and TensorRT-LLM needs `--trtllm-return-metrics`;
both change the request, so both are part of the config hash. A server that
sends nothing leaves nothing. See
[Per-request server numbers](load-sweeps.md#per-request-server-numbers)
for the field mapping and the pinned upstream sources.

### Stream conformance

`collect-api` checks each stream for three server or proxy behaviours that
leave a run looking healthy while its timing or tool calls are wrong. A rule
that trips does not fail the run. `api_evidence.json` gets a
`stream_conformance` section with status `inconclusive` and the rule's
message, and `collect-api` prints it. A rule runs only when the stream gives
it something to judge; the section lists the rules that ran (`pass` when none
tripped, `not_checked` when none applied). Messages never quote the answer.

| Rule | Trips when | Effect |
| --- | --- | --- |
| `reasoning-in-content` | the answer opens with a `<think>` block, holds a `</think>` with no opening tag (a chat template that prefills it), or opens with harmony channel markup (`<\|channel\|>`, `<\|start\|>`, or `analysis...assistantfinal` once the special tokens are stripped). The server's reasoning parser is off or wrong, so the first content token is really the first reasoning token. An empty `<think></think>` is ignored | `compare` leaves out the run's time to first content |
| `buffered-stream` | 16 or more content, reasoning or tool call events arrived at 8 or more events per network read on average. An unbuffered server sends each event as its own HTTP chunk and each read returns at most one chunk, so a healthy stream averages close to one. Only a server or proxy that holds the stream back (nginx `proxy_buffering on`, a gateway that batches) packs that many into each read, and the client saw them late | `compare` leaves out the run's time to first content |
| `tool-call-in-content` | tools were offered, no structured `tool_calls` arrived, and the answer holds a tool call marker (Hermes `<tool_call>`, `<\|tool_call\|>`, Mistral `[TOOL_CALLS]`, Llama `<\|python_tag\|>`, DeepSeek `<｜tool▁calls▁begin｜>`). The server's tool parser is off | the run is inconclusive; timing stands |

The cases under
[`tests/optimizer/fixtures/conformance/streams`](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/tests/optimizer/fixtures/conformance/streams/streams.json)
are SSE bodies in the shapes vLLM, SGLang, llama.cpp, Gemini and harmony
servers send, each with the network reads to cut it into (`events`,
`events:N`, `bytes:N` or `whole`), the content, delta counts and tool calls a
parser must recover, and the rules that must run and trip. Another harness can
replay the same files against its own stream parser. `sweep-api` and
`replay run` apply the same rules to every request and withhold the timings a
tripped rule makes wrong; see
[Stream conformance](load-sweeps.md#stream-conformance) in the sweep
guide.

### Viewing a run as a trace

```bash
uv run llmtracefx-optimizer export perfetto \
  --record output/local-vllm/record.json \
  --api-evidence output/local-vllm/api_evidence.json \
  --server-metrics output/local-vllm/server_metrics_evidence.json \
  --output output/local-vllm/trace.json
```

Open `trace.json` in [ui.perfetto.dev](https://ui.perfetto.dev). Swap
`perfetto` for `otlp` to get OTLP/JSON instead.

`export perfetto-proto` writes the same run as a native Perfetto protobuf
trace (TracePacket and TrackEvent), which also holds tracks the Chrome JSON
format cannot:

```bash
uv run llmtracefx-optimizer export perfetto-proto \
  --record output/local-vllm/record.json \
  --api-evidence output/local-vllm/api_evidence.json \
  --gpu-energy output/local-vllm/gpu_energy_evidence.json \
  --output output/local-vllm/trace.pftrace

uv run llmtracefx-optimizer export perfetto-proto \
  --sweep output/sweep/ --gpu-energy output/sweep/gpu_energy_evidence.json \
  --output output/sweep/sweep.pftrace
```

- One run: the spans, the SSE events as instants, the cumulative output
  characters as a counter, and one power counter in watts per GPU from the
  `--gpu-energy` samples.
- A sweep (`sweep.json` or its directory): one slice per point, one slice per
  request on shared lanes so overlapping requests stay visible, a flow from
  each request's scheduled time to its dispatch (so dispatch lag is a drawn
  arrow), a first token instant, a derived requests in flight counter, and
  the power counters on the same clock.

Power is drawn only when the evidence window holds the whole run (its
`started_at` to `ended_at`) or the whole sweep.
Samples are placed by the evidence's alignment assumption, which is in each
power track's description. Anything left out is listed as
`Not exported: ...`. No dependency is added; the encoder is pure Python and
was checked against the Perfetto protos and `trace_processor` v59.1. The JSON
`export perfetto` stays as the fallback for tools that only read Chrome
traces.

### Exporting GenAI metrics

```bash
uv run llmtracefx-optimizer export otlp-metrics output/ \
  --output output/genai-metrics.jsonl
```

Pass record files or directories. Directories are searched for `record.json`,
and `api_evidence.json` and `server_metrics_evidence.json` next to each record
are used when present. All runs go into one cumulative histogram per metric
and attribute set. Each point carries `llmtracefx.provenance` and
`llmtracefx.source`, so values measured in different ways stay apart, and each
run is linked to its `export otlp` trace through an exemplar. Local runs are
skipped. Every value that is left out is listed as `Not exported: ...`.

| Metric | Derived from | Left out when |
| --- | --- | --- |
| `gen_ai.client.inference.duration` | `record.timing.total` | no total in ms |
| `gen_ai.client.inference.time_to_first_chunk` | first reasoning or content event in the API timeline | not streamed, no chunk arrived, or the run ended in tool calls |
| `gen_ai.client.inference.time_per_output_chunk` | gaps between consecutive reasoning or content events | as above, or fewer than two chunks, or the event list was truncated |
| `gen_ai.client.inference.operation.input_tokens`, `.output_tokens` | `record.tokens` | token counts are estimated or have no provenance |
| `gen_ai.server.time_to_first_token` | vLLM or SGLang TTFT histogram | the server window is not attributable, holds more than one request, or the run failed |
| `gen_ai.server.time_per_output_token` | vLLM or SGLang TPOT histogram | as above; vLLM records 0 for one-token replies, and TGI's per-token mean includes prefill, so neither is mapped |
| `gen_ai.server.request.duration` | vLLM, SGLang or TGI end to end latency histogram | as above |
| `llmtracefx.gpu.energy`, `llmtracefx.gpu.power.average` | `gpu_energy_evidence.json` next to the record | the evidence is refused, its window is shared with another run, or the run failed |
| `hw.energy` | per GPU energy in `gpu_energy_evidence.json` | as above, or the GPU has no UUID, or its window overlaps another window on the same GPU |

`hw.energy` follows the hardware semantic conventions at
[`open-telemetry/semantic-conventions@fb30ca1` (v1.45.0)](https://github.com/open-telemetry/semantic-conventions/blob/fb30ca17193b551473b1f43c315482918ab6987c/model/hardware/common-metrics.yaml#L4-L16):
a monotonic sum in J with `hw.type` set to `gpu`, `hw.id`, and `hw.name`. There
is one point per GPU per evidence window. `hw.id` is the SHA-256 of the GPU
UUID, so it stays the same across runs and hosts, and a GPU with no UUID is
left out. The points use delta temporality, since the windows of different
runs leave gaps that a cumulative total would hide. To get a running total in
Prometheus, put the Collector `delta_to_cumulative` processor before the
`prometheus` exporter. Without it, the exporter in Collector contrib 0.165.0
only adds a window that starts exactly where the previous one ended, and
otherwise keeps just the latest window. The observation count does not
include these points, since they repeat the `llmtracefx.gpu.energy` values.

## Ollama native API

```bash
uv run llmtracefx-optimizer collect-ollama \
  --run-id ollama-baseline \
  --model qwen3:0.6b \
  --prompt-file examples/optimizer/api-smoke-prompt.txt \
  --output-dir output/ollama-baseline \
  --max-output-tokens 64
```

`--endpoint` defaults to `http://127.0.0.1:11434` and `--api` to `chat`.
The record's `timing.model_load`, `timing.prefill` and `timing.decode` come
from Ollama's `load_duration`, `prompt_eval_duration` and `eval_duration`,
labelled `provider_reported`. `ollama_evidence.json` keeps the raw
nanosecond fields and the client TTFT. Add `--dry-run` to write the request
plan without sending anything. See
[`docs/load-sweeps.md`](load-sweeps.md#sweep-ollama) for the field
mapping and `sweep-ollama`. To watch the same timers in Prometheus for
every request sent through a proxy, run the
[Ollama metrics exporter](ollama-exporter.md).
