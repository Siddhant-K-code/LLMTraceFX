# Ollama metrics exporter

Ollama serves no metrics endpoint
([ollama/ollama#3144](https://github.com/ollama/ollama/issues/3144) is
open). It does report its own timers and token counts on the final chunk of
every `/api/chat` and `/api/generate` response, which `collect-ollama`
already reads for one request.

`ollama-exporter` is a small proxy that puts those numbers on a Prometheus
endpoint for all traffic. It forwards every request to one Ollama server,
passes the response back byte for byte, reads each final chunk as it goes by
and serves what it saw at `/metrics`. It can also push the same numbers as
OTLP/HTTP JSON. It uses only the standard library, like the collectors.

- [Quick start](#quick-start)
- [What it counts](#what-it-counts)
- [Metrics](#metrics)
- [Provenance](#provenance)
- [Queries](#queries)
- [OTLP](#otlp)
- [Security](#security)
- [Limits](#limits)

## Quick start

```bash
uv run llmtracefx-optimizer ollama-exporter --port 11435
```

```text
ollama-exporter: forwarding http://127.0.0.1:11435 to Ollama 0.35.1 at http://127.0.0.1:11434
ollama-exporter: Prometheus metrics at http://127.0.0.1:11435/metrics
ollama-exporter: point clients at OLLAMA_HOST=http://127.0.0.1:11435; only requests sent through this proxy are counted
```

Point clients at the proxy instead of Ollama, for example the `ollama` CLI
or the base URL of any client library:

```bash
OLLAMA_HOST=127.0.0.1:11435 ollama run qwen2.5:0.5b-instruct-q4_K_M \
  "Say hello in five words."
```

Then scrape it. Against Ollama 0.35.1 with the model unloaded first, this
printed (bucket, count and in-flight lines left out):

```text
$ curl -s http://127.0.0.1:11435/metrics | grep 'route="generate"' \
    | grep -v -e _bucket -e _count -e in_flight
llmtracefx_ollama_proxy_requests_total{route="generate",code="200"} 1
llmtracefx_ollama_generations_total{route="generate",model="qwen2.5:0.5b-instruct-q4_k_m",done_reason="stop",provenance="provider_reported",source="ollama_metrics"} 1
llmtracefx_ollama_total_duration_seconds_sum{route="generate",model="qwen2.5:0.5b-instruct-q4_k_m",done_reason="stop",provenance="provider_reported",source="ollama_metrics"} 0.575055958
llmtracefx_ollama_load_duration_seconds_sum{route="generate",model="qwen2.5:0.5b-instruct-q4_k_m",done_reason="stop",provenance="provider_reported",source="ollama_metrics"} 0.524430208
llmtracefx_ollama_prompt_eval_duration_seconds_sum{route="generate",model="qwen2.5:0.5b-instruct-q4_k_m",done_reason="stop",provenance="provider_reported",source="ollama_metrics"} 0.023527
llmtracefx_ollama_eval_duration_seconds_sum{route="generate",model="qwen2.5:0.5b-instruct-q4_k_m",done_reason="stop",provenance="provider_reported",source="ollama_metrics"} 0.025007
llmtracefx_ollama_prompt_tokens_total{route="generate",model="qwen2.5:0.5b-instruct-q4_k_m",done_reason="stop",provenance="provider_reported",source="ollama_metrics"} 35
llmtracefx_ollama_prompt_cached_tokens_total{route="generate",model="qwen2.5:0.5b-instruct-q4_k_m",done_reason="stop",provenance="provider_reported",source="ollama_metrics"} 0
llmtracefx_ollama_generated_tokens_total{route="generate",model="qwen2.5:0.5b-instruct-q4_k_m",done_reason="stop",provenance="provider_reported",source="ollama_metrics"} 8
llmtracefx_ollama_proxy_time_to_first_chunk_seconds_sum{route="generate",model="qwen2.5:0.5b-instruct-q4_k_m",provenance="measured_wall_clock",source="ollama_exporter_clock"} 0.5502409170148894
```

The 0.52 s model load is in Ollama's `load_duration` and in the proxy's
time to the first chunk. The CLI's other requests, such as its `HEAD /`
heartbeat, are counted under route `other`.

A Prometheus scrape job needs nothing special:

```yaml
scrape_configs:
  - job_name: ollama
    static_configs:
      - targets: ["127.0.0.1:11435"]
```

Use `--upstream` for an Ollama somewhere else, such as
`--upstream http://ollama:11434` in Compose. A path prefix, for an Ollama
behind another proxy, is kept. `--metrics-path` moves the metrics endpoint;
it may not be under `/api` or `/v1`, where it would hide an Ollama route.

## What it counts

- **Only requests sent through the proxy.** A client that talks to Ollama
  directly is invisible to it, and nothing is estimated for that traffic.
  Every metric's help text says so.
- **Ollama's own numbers from the done chunk** of `/api/chat` and
  `/api/generate`, streamed or not. A field Ollama left out (most are
  `omitempty`) is not observed; it is never recorded as zero. A reported
  zero, such as `prompt_eval_cached_count: 0`, is recorded. A field that is
  not a non-negative integer is left out and counted in
  `malformed_fields_total`.
- **The proxy's own time to the first chunk** of a streamed response, on its
  own clock.
- **The HTTP status of every response**, on every route, and every request
  that did not end in a complete response.

The OpenAI-compatible `/v1` routes, `/api/embed` and the rest are forwarded
too, but Ollama sends no timers there, so they are counted by status only,
as route `other`.

## Metrics

Every name starts with `llmtracefx_ollama_`. Durations are in seconds.

| Metric | Type | Labels | What it is |
| --- | --- | --- | --- |
| `exporter_info` | gauge | `version`, `upstream` | Always 1 |
| `proxy_requests_total` | counter | `route`, `code` | Responses Ollama returned, by route (`chat`, `generate` or `other`) and HTTP status |
| `proxy_failures_total` | counter | `route`, `reason` | Requests that did not end in a complete response, see below |
| `proxy_in_flight_requests` | gauge | `route` | Requests being forwarded now |
| `generations_total` | counter | native | Done chunks |
| `total_duration_seconds` | histogram | native | Ollama's `total_duration`: request handling to the final chunk, including load and any wait for a slot |
| `load_duration_seconds` | histogram | native | Ollama's `load_duration`: scheduling and loading the model |
| `prompt_eval_duration_seconds` | histogram | native | Ollama's `prompt_eval_duration`: evaluating the prompt tokens that were not cached |
| `eval_duration_seconds` | histogram | native | Ollama's `eval_duration`: generating the response tokens |
| `prompt_tokens_total` | counter | native | Ollama's `prompt_eval_count`, including cached tokens |
| `prompt_cached_tokens_total` | counter | native | Ollama's `prompt_eval_cached_count` |
| `generated_tokens_total` | counter | native | Ollama's `eval_count` |
| `malformed_fields_total` | counter | `route`, `field` | Done-chunk fields that were not a non-negative integer |
| `proxy_time_to_first_chunk_seconds` | histogram | `route`, `model`, `provenance`, `source` | From starting to send a streamed request to the first chunk with content, thinking or a tool call |
| `otlp_push_failures_total` | counter | `reason` | Failed OTLP pushes: `unreachable` or `http_status` |

The native labels are `route`, `model`, `done_reason`, `provenance` and
`source`. `model` is the name Ollama returned, in the form Ollama resolves
it to: lowercase, with a `:latest` tag when none is given, and without a
`scheme://` or the default `registry.ollama.ai/library/` prefix. So `Llama3.2`,
`llama3.2:latest` and `registry.ollama.ai/library/llama3.2` are all
`llama3.2:latest`. After 100 distinct models, any new one is counted as
`other`, and a done chunk without a model as `unknown`. `done_reason` is
`stop`, `length`, `load` or `unload`, and anything else is `other`, so a
new value cannot grow the label set.

The first-chunk time is recorded only for streams that reached their done
chunk, and includes any model load and queueing, as a client would see it.
Unstreamed responses have none.

The failure reasons are:

| Reason | Meaning |
| --- | --- |
| `upstream_unreachable` | The proxy could not connect to Ollama and answered 502 |
| `upstream_error` | The connection to Ollama failed or timed out mid-request, or a body was shorter than its `Content-Length`. Before a response, the proxy answers 502, or 504 on a timeout; after one, it closes the client connection so the client sees a broken response |
| `client_closed` | The client went away before the response was relayed |
| `stream_error` | A 200 stream carried an `{"error": ...}` line |
| `stream_decode` | A line that is not a JSON chunk |
| `stream_truncated` | The body ended before the done chunk |

A failed request adds nothing to the native metrics.

## Provenance

Ollama's timers are labelled `provider_reported` with source
`ollama_metrics`, the same as `collect-ollama`. The proxy's first-chunk time
is labelled `measured_wall_clock` with source `ollama_exporter_clock`. Both
follow the [provenance rules](evidence.md#canonical-evidence):
`measured_native` is kept for a native profiler or hardware counter that
LLMTraceFX reads itself, and Ollama's timers are numbers the server reports
about its own work.

## Queries

Decode throughput per model, from Ollama's own timers:

```promql
sum by (model) (rate(llmtracefx_ollama_generated_tokens_total[5m]))
  / sum by (model) (rate(llmtracefx_ollama_eval_duration_seconds_sum[5m]))
```

Share of prompt tokens read from the prompt cache:

```promql
sum(rate(llmtracefx_ollama_prompt_cached_tokens_total[5m]))
  / sum(rate(llmtracefx_ollama_prompt_tokens_total[5m]))
```

95th percentile model load time:

```promql
histogram_quantile(0.95,
  sum by (le, model) (rate(llmtracefx_ollama_load_duration_seconds_bucket[5m])))
```

Requests that failed, by reason:

```promql
sum by (reason) (rate(llmtracefx_ollama_proxy_failures_total[5m]))
```

Ollama leaves out a field that is zero, so a sum over requests is right
either way. A malformed field is left out of its own metric only, so a
ratio of two metrics is off by that request; `malformed_fields_total`
counts how often that happened.

## OTLP

`--otlp-endpoint http://127.0.0.1:4318/v1/metrics` also POSTs every metric
except `exporter_info` and `otlp_push_failures_total` as OTLP/HTTP JSON,
every `--otlp-interval` seconds (60 by default) and once at shutdown. The
values are cumulative from the proxy's start. Counters are monotonic sums
and histograms carry their minimum and maximum. The resource names
`service.name` `llmtracefx-ollama-exporter` and Ollama's `server.address`
and `server.port`. Labels become attributes: `model` becomes
`gen_ai.response.model`, `code` becomes `http.response.status_code`,
`reason` becomes `error.type`, `provenance` and `source` become
`llmtracefx.provenance` and `llmtracefx.source`, and the rest are under
`llmtracefx.ollama.`.

No authentication headers are sent. For a collector that needs them, point
the exporter at a local Collector, or have the Collector scrape `/metrics`
with its `prometheus` receiver instead. A failed push is counted and
reported once on stderr until it recovers; it never stops the proxy.

## Security

Ollama has no authentication, so anyone who can reach the proxy can use the
model server and read its metrics. The proxy listens on 127.0.0.1 by
default and refuses a non-loopback `--host` unless `--allow-remote` is
given.

The proxy adds no credentials. It forwards the client's headers, including
any `Authorization`, except the connection-specific ones RFC 9110 lists and
any named in `Connection`. It refuses an absolute-form request target, a
request with both `Content-Length` and `Transfer-Encoding`, and a transfer
coding other than `chunked`, so it cannot be used to reach another host or
to smuggle a second request. It also refuses a `#`, and a path with a `.`
or `..` segment, a `;`, a backslash, a percent-encoded slash or backslash,
or a `%` left after decoding once, so a gateway behind `--upstream
http://host/prefix` cannot resolve a request out of `prefix`, even by
decoding twice. Ollama's API uses none of them. Plain `http` is allowed
for `--upstream` and `--otlp-endpoint` on any host, because Ollama serves
only plain HTTP.

## Limits

- One upstream per proxy.
- HTTP/1.x only, without TLS on the listening side; put a TLS terminator in
  front for remote clients.
- The histogram buckets are fixed, from 5 ms to 500 s.
- No per-request log. For one request's full record use `collect-ollama`.
- The model label keeps at most 100 distinct models; later ones share
  `other`. Restart the proxy to reset it.
