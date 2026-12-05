# Evidence, collection and export

Every collector writes the same evidence model, so a run is gated,
compared and exported the same way whichever collector produced it. The
commands for each collector are in [Measure](measure.md).

## Canonical evidence

Inference collectors and the llama.cpp importer produce `ExperimentRecord`
schema version 1. Instruments collection writes a separate, typed evidence
record for trace capabilities and supported Metal tables. Numeric measurements
carry a unit and a provenance:

- `measured_native`
- `measured_wall_clock`
- `provider_reported`
- `derived`
- `estimated`

Unavailable observations remain absent. They are not converted to zeros or
relabelled as measurements.

## Collection

- **MLX and MLX-LM:** run an existing local model directory on Apple silicon
  and record normalized timing and memory evidence. LLMTraceFX does not
  download the model.
- **OpenAI-compatible streaming APIs:** record client-observed headers,
  first-byte timing, first visible content, inter-event timing, completion
  state, and provider-reported usage without persisting the credential.
- **llama.cpp:** convert captured stdout and stderr into the canonical evidence
  schema. This parser does not launch or configure llama.cpp.
- **Ollama native API:** stream one request through `/api/chat` or
  `/api/generate` and record the server's own `load_duration`,
  `prompt_eval_duration`, `eval_duration`, `total_duration` and token counts
  (including `prompt_eval_cached_count`) as `provider_reported`, next to the
  client-measured TTFT and gaps between chunks. Ollama's OpenAI-compatible
  route drops these timers.
- **Apple Instruments:** check `xctrace` capability, print an execution plan,
  record a local command, or import an existing trace bundle. Supported Metal
  tables are reported narrowly rather than treated as generic GPU utilization.
- **NVIDIA GPU energy (NVML):** run one command and record device wide GPU
  energy from the driver's energy counter, plus sampled power. Totals are only
  highlighted when no other process used the GPU during the window. A running
  dcgm-exporter can be read instead with `--source dcgm-exporter`, and AMD
  GPUs with `--source amdsmi`.
- **Native Qwen MTP:** emit a capability report and an explicit unsupported
  record when the installed stack cannot produce trustworthy native-MTP
  evidence.
- **Server-side metrics (vLLM, SGLang, llama.cpp, TensorRT-LLM, NVIDIA
  Dynamo, legacy TGI):**
  snapshot a Prometheus endpoint before and after a run and diff the two.
  Server numbers such as queue time, server TTFT and cached prompt tokens by
  cache tier are only reported when the window provably contains exactly the
  requests you sent. Otherwise the window is marked `contaminated`,
  `incomplete`, `counter_reset`, `stats_not_enabled`, or `unverifiable`. KV
  cache usage is recorded as a point sample at each scrape. The TGI profile
  is legacy: Text Generation Inference is archived upstream, so the profile
  still reads existing servers with the same exit codes, adds a note to the
  evidence (`server-metrics diff` also prints it to stderr), and gets no new
  metrics.
- **Trace replay (Mooncake, BurstGPT requests and sessions, AIPerf
  `single_turn` and `multi_turn`, Weka agentic sessions, GitHub Copilot coding
  agent sessions, OpenTelemetry GenAI spans):** check a published
  arrival trace, plan its schedule offline, and replay it against an
  OpenAI-compatible endpoint at the recorded arrival times. Synthetic prompts
  keep Mooncake's and Weka's prefix sharing. `export otlp` output replays
  directly. A malformed trace is refused, not repaired.

## Export to observability tools

`export otlp` writes a record as OpenTelemetry spans in OTLP/JSON, using the
GenAI semantic conventions (`gen_ai.*`). The Collector `otlp_json_file` receiver
can read it, and it can be POSTed to any OTLP/HTTP `/v1/traces` endpoint, so
Jaeger, Tempo, Phoenix, or Langfuse can show it. `export perfetto` writes a
Chrome trace for [ui.perfetto.dev](https://ui.perfetto.dev).
`export perfetto-proto` writes a native Perfetto protobuf trace of one run or a
whole load sweep, with GPU power and in-flight counter tracks and flows from
each request's scheduled time to its dispatch. All outputs are
deterministic: IDs derive from the `run_id`, and every timing keeps its
provenance as a `llmtracefx.*` attribute. With `--api-evidence`, provider
reported cache reads, cache writes and reasoning tokens are written as
`gen_ai.usage.cache_read.input_tokens`,
`gen_ai.usage.cache_write.input_tokens` and
`gen_ai.usage.reasoning.output_tokens`, so trace backends show cache hits and
reasoning natively. A count the provider did not report is left out, never
written as zero.

`export otlp-metrics` aggregates many API runs into GenAI histograms in
OTLP/JSON: client duration, time to first chunk, time per chunk, token counts,
and server TTFT, TPOT and request duration. The same Collector receiver reads
it, and it can be POSTed to `/v1/metrics`. A value that was not measured is
left out, never filled in. GPU energy and average power from `gpu-energy`
evidence are exported as `llmtracefx.gpu.energy` and
`llmtracefx.gpu.power.average`, since the GenAI conventions have no energy
metric. Energy is also written as the OpenTelemetry hardware metric
`hw.energy`, one point per GPU, so backends that know the hardware conventions
can chart it with no mapping.

`export benchmark-report` writes each point of a load sweep as an llm-d
Benchmark Report v0.2 file, the format llm-d-benchmark uses to compare
harnesses. Fields the sweep did not measure are left out. See
[Benchmark Report v0.2 export](load-sweeps.md#benchmark-report-v02-export).

A Collector config that reads both outputs. The receiver was renamed from
`otlpjsonfile` to `otlp_json_file` in opentelemetry-collector-contrib
v0.154.0; the old name still works as a deprecated alias and logs a warning.
`start_at` defaults to `end`, which skips everything already in a file
written before the Collector started, so set it to `beginning`:

```yaml
receivers:
  otlp_json_file:
    include:
      - /path/to/exports/*.jsonl
    start_at: beginning
exporters:
  debug:
    verbosity: basic
service:
  pipelines:
    traces:
      receivers: [otlp_json_file]
      exporters: [debug]
    metrics:
      receivers: [otlp_json_file]
      exporters: [debug]
```
