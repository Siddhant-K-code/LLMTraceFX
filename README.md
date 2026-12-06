<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/llmtracefx-lockup-inverse.svg">
    <img src="assets/brand/llmtracefx-lockup.svg" alt="LLMTraceFX" width="309">
  </picture>
</p>

<p align="center">
  <strong>Measure what happened. Verify that it was correct. Optimize only what the evidence supports.</strong>
</p>

<p align="center">
  <a href="https://siddhant-k-code.github.io/LLMTraceFX/">Docs</a>
  ·
  <a href="#quickstart">Quickstart</a>
  ·
  <a href="#current-capabilities">Capabilities</a>
  ·
  <a href="#research--publication">Research</a>
  ·
  <a href="SELF_HOST_GLM_RUNBOOK.md">Modal runbook</a>
  ·
  <a href="https://siddhantkhare.com/writing/ttft-http-client">Methods example</a>
  ·
  <a href="DESIGN.md">Design system</a>
</p>

<p align="center">
  <a href="https://github.com/Siddhant-K-code/LLMTraceFX/actions/workflows/ci.yml"><img src="https://github.com/Siddhant-K-code/LLMTraceFX/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/Siddhant-K-code/LLMTraceFX/actions/workflows/codeql.yml"><img src="https://github.com/Siddhant-K-code/LLMTraceFX/actions/workflows/codeql.yml/badge.svg?branch=main" alt="CodeQL status"></a>
  <a href="https://pypi.org/project/llmtracefx/"><img src="https://img.shields.io/pypi/v/llmtracefx" alt="PyPI version"></a>
  <a href="https://pepy.tech/projects/llmtracefx"><img src="https://static.pepy.tech/personalized-badge/llmtracefx?period=total&amp;units=INTERNATIONAL_SYSTEM&amp;left_color=BLACK&amp;right_color=GREEN&amp;left_text=downloads" alt="PyPI downloads"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue" alt="Python 3.11, 3.12, 3.13">
  <a href="#perf-gate-in-ci"><img src="https://img.shields.io/badge/GitHub%20Action-perf%20gate-orange?logo=githubactions&amp;logoColor=white" alt="GitHub Action: perf gate"></a>
</p>

<p align="center">
  <img src="assets/brand/social-preview.png" alt="LLMTraceFX evidence and optimization report preview using synthetic example data" width="820">
</p>

<p align="center"><sub>The report values in this preview are synthetic interface examples, not benchmark results.</sub></p>

LLMTraceFX is an evidence-first inference toolkit for local models and
OpenAI-compatible streaming APIs. It collects measurements into one canonical
schema, checks model output with deterministic workloads, and recommends a
configuration only when it satisfies an explicit policy.

The main workflow is:

1. **Measure** with a collector or import an existing runtime artifact.
2. **Verify** the response against a pinned workload and retain failed or
   incomplete evidence.
3. **Compare and tune** candidates under one objective and stated constraints.
4. **Optimize** only after the collected evidence supports a recommendation.

Related project: [agent-strace](https://github.com/Siddhant-K-code/agent-trace)
records coding-agent sessions (tool calls and decisions). LLMTraceFX measures
inference requests. The two share no code or dependencies; both can export
OpenTelemetry.

## Demo

The [evidence viewer Space](https://huggingface.co/spaces/siddhant-k-code/llmtracefx-evidence-viewer)
loading one real `collect-api` request to a local llama.cpp server
(Qwen2.5-0.5B-Instruct Q4_K_M, Apple M5 Pro) with its server metrics, then the
exported trace in Perfetto. It is a single request, not a benchmark result.

https://github.com/user-attachments/assets/fb060a1a-79d6-4f66-8d0c-735f92f0e793

## Research / Publication

Research based on earlier LLMTraceFX work is published as the peer-reviewed
conference paper **[Understanding GPU-Level Bottlenecks in Large Language Model
Inference](https://doi.org/10.1007/978-3-032-27448-9_18)** by Shubhanshu
Kushwaha, Mamata Samal, and Siddhant Khare. It appears in the *Proceedings of
International Conference on Data, Electronics and Computing: ICDEC 2025, Volume
1*, *Lecture Notes in Networks and Systems*, vol. 2003 (Springer, Cham, 2026),
pp. 211–224; first online August 2, 2026.

The paper discusses profiling LLM inference with LLMTraceFX, including memory
bandwidth, GPU interconnects, kernel overhead, and prefill/decoding. It reflects
an earlier research snapshot: this repository has continued evolving, and
current features and results should not be assumed to appear in or have been
validated by the paper.

```bibtex
@inproceedings{kushwaha2026gpu,
  author    = {Shubhanshu Kushwaha and Mamata Samal and Siddhant Khare},
  title     = {Understanding GPU-Level Bottlenecks in Large Language Model Inference},
  booktitle = {Proceedings of International Conference on Data, Electronics and Computing: ICDEC 2025, Volume 1},
  series    = {Lecture Notes in Networks and Systems},
  volume    = {2003},
  pages     = {211--224},
  publisher = {Springer},
  address   = {Cham},
  year      = {2026},
  doi       = {10.1007/978-3-032-27448-9_18},
  url       = {https://doi.org/10.1007/978-3-032-27448-9_18}
}
```

For research collaboration, reproducibility questions, or LLMTraceFX usage,
contact [siddhantkhare2694@gmail.com](mailto:siddhantkhare2694@gmail.com).
Please use [GitHub Issues](https://github.com/Siddhant-K-code/LLMTraceFX/issues)
for bug reports.

## Install

```bash
uv tool install llmtracefx
```

This installs the `llmtracefx-*` commands from
[PyPI](https://pypi.org/project/llmtracefx/) into their own environment and puts
them on your `PATH`. The base install has no third-party runtime dependencies.
Extras use the usual syntax, for example `uv tool install "llmtracefx[mlx]"` on
macOS arm64. `yaml` adds YAML configs and policies (JSON needs nothing), and
`legacy` adds the dependencies of the earlier analyzer, API, and dashboard.

- Run one command without installing:
  `uvx --from llmtracefx llmtracefx-optimizer --help`.
- Use the library in a project: `uv add llmtracefx`.
- `pip install llmtracefx` also works.

The Quickstart below clones the repository instead, because it reads example
files from the source tree and uses the locked dependencies.

## Quickstart

The LLMTraceFX commands in this path use no API key, model download, network
request, or accelerator. Cloning the repository and installing uncached
dependencies can use the network. The commands then audit the environment,
materialize a deterministic workload plan, and write an inspectable API request
plan.

```bash
git clone https://github.com/Siddhant-K-code/LLMTraceFX.git
cd LLMTraceFX
uv sync --locked

mkdir -p output/quickstart

uv run llmtracefx-optimizer manifest \
  --output output/quickstart/environment.json

uv run llmtracefx-optimizer workloads generate-matrix \
  --model-id example/local-model \
  --model-family qwen3_next \
  --context-tiers 2k \
  --max-tokens 16 \
  --output-dir output/quickstart/matrix

env -u LLMTRACEFX_QUICKSTART_NO_KEY uv run llmtracefx-optimizer collect-api \
  --run-id api-plan \
  --provider example \
  --endpoint https://example.com/v1/chat/completions \
  --model-id example-model \
  --prompt-file examples/optimizer/api-smoke-prompt.txt \
  --output-dir output/quickstart/api-plan \
  --api-key-env LLMTRACEFX_QUICKSTART_NO_KEY \
  --dry-run
```

The last command writes `output/quickstart/api-plan/request_plan.json`. Its
`network_request_performed` field is `false`, and the dry run does not read an
API credential because the named variable is explicitly unset. In general, a
dry run does not require or transmit a credential. If its named variable is
already set, it reads the value only to detect unsafe embedding and redact the
plan.

Two more offline commands describe the optional Modal deployment harness:

```bash
uv run llmtracefx-deploy recipe
uv run llmtracefx-deploy budget --credit-usd 30
```

Neither command imports Modal, authenticates, creates resources, or performs a
network request.

### Measure a model on a local server

The commands above send nothing. To end in a measured result, point
`workloads run-api` at an OpenAI-compatible server you already run. This path
was tested with Ollama 0.35.1 and `mlx_lm.server` on an Apple M5 Pro laptop.
After the model is pulled (about 400 MB), `run-api` takes a few seconds.

```bash
ollama pull qwen2.5:0.5b-instruct-q4_K_M

uv run llmtracefx-optimizer workloads generate-matrix \
  --model-id qwen2.5:0.5b-instruct-q4_K_M \
  --model-family qwen2 \
  --context-tiers 2k \
  --output-dir output/quickstart/local-matrix

export LLMTRACEFX_LOCAL_KEY=local-server-ignores-this-placeholder

uv run llmtracefx-optimizer workloads run-api \
  --matrix output/quickstart/local-matrix/manifest.json \
  --output-dir output/quickstart/local-results \
  --provider ollama \
  --endpoint http://localhost:11434/v1/chat/completions \
  --model-id qwen2.5:0.5b-instruct-q4_K_M \
  --api-key-env LLMTRACEFX_LOCAL_KEY \
  --mode autoregressive \
  --category structured_json prose_reasoning

uv run llmtracefx-optimizer workloads summarize \
  --results output/quickstart/local-results
```

`run-api` prints each row's status and, for a completed row, whether the model
passed the task. A 0.5B model typically gets the JSON task right and misses
the reasoning one:

```text
[COMPLETED] structured-json-profile-extraction-2k-autoregressive (task pass: structured_json_exact_field_match=1.00)
[COMPLETED] prose-reasoning-two-train-gap-2k-autoregressive (task fail: exact_answer_pattern_match=0.00)
```

A row can instead end `failed` (the server returned an error or the stream
broke), `inconclusive` (the answer could not be graded) or `unsupported`.
`summarize` prints the pass rate and correct cases per minute as JSON. Each
row's evidence is under `output/quickstart/local-results/runs/<row>/`.

- **Credential:** `run-api` always reads a key from the variable named by
  `--api-key-env` and refuses an empty one. These servers ignore it, so any
  placeholder works. Choose one the model will not write, because the key is
  redacted wherever it appears in a stored response. Plain `http` is accepted
  only for `localhost`, `127.0.0.1` and `::1`, and such a request skips any
  configured proxy.
- **Other servers:** for `mlx_lm.server` or `llama-server`, set `--endpoint`
  to `http://localhost:8080/v1/chat/completions` (both default to port 8080),
  `--model-id` to the model the server loaded, and `--provider` to a label for
  the evidence. Only Ollama and `mlx_lm.server` were tested.
- **Measured:** the client-observed wall clock of each row (time to first
  token, the gaps between streamed deltas, and total time) and the task
  verdict. The first row includes the server loading the model if it was not
  loaded yet. For a warm measurement, rerun `run-api` with a new
  `--output-dir`.
- **Not measured:** energy or power, memory, a prefill and decode split, and
  token counts. Ollama reports usage in a stream only when the request asks for
  it, and `run-api` does not ask.
- **Code rows:** `code_completion` rows are graded by running the answer, which
  `run-api` refuses for any endpoint. Run them with `workloads run` against a
  local MLX checkpoint.

## Current capabilities

Each area has a full guide on the
[docs site](https://siddhant-k-code.github.io/LLMTraceFX/).

| Area | What it does | Guide |
| --- | --- | --- |
| Canonical evidence | One `ExperimentRecord` schema. Every number carries a unit and a provenance (`measured_native`, `measured_wall_clock`, `provider_reported`, `derived` or `estimated`), and a missing value stays absent instead of becoming zero. | [Evidence](https://siddhant-k-code.github.io/LLMTraceFX/evidence/#canonical-evidence) |
| Collect | `collect-mlx` on Apple silicon, `collect-api` for OpenAI-compatible streaming APIs, `collect-ollama` for Ollama's own timers, and the engine's view of the same request from vLLM, SGLang, llama.cpp, TensorRT-LLM or NVIDIA Dynamo metrics. | [Measure](https://siddhant-k-code.github.io/LLMTraceFX/measure/) |
| Replay traffic | `replay` sends a published arrival trace at its recorded times. Nine formats, including Mooncake, BurstGPT, AIPerf, Weka and OTel GenAI spans. | [Trace replay](https://siddhant-k-code.github.io/LLMTraceFX/trace-replay/) |
| Hardware | Apple Instruments and Metal tables, and per-run GPU energy from NVML (NVIDIA) or amdsmi (AMD). | [Instruments and GPU energy](https://siddhant-k-code.github.io/LLMTraceFX/hardware-evidence/) |
| Load sweeps | `sweep-api`, `sweep-llama-cpp`, `sweep-mlx` and `sweep-ollama` step through concurrency levels and report latency, goodput and the server's scheduling counters. | [Load sweeps](https://siddhant-k-code.github.io/LLMTraceFX/load-sweeps/) |
| Ollama metrics | `ollama-exporter` is a proxy that serves Ollama's own timers and token counts, for the requests sent through it, as Prometheus metrics and optionally OTLP. | [Ollama metrics exporter](https://siddhant-k-code.github.io/LLMTraceFX/ollama-exporter/) |
| Import | Results from vLLM bench, AIPerf, GuideLLM, SGLang bench, trtllm-bench and llama-bench, plus captured llama.cpp output, checked against known tool bugs. | [Importers](https://siddhant-k-code.github.io/LLMTraceFX/importers/) |
| Export | OTLP traces and metrics with the GenAI semantic conventions, Perfetto traces, and llm-d Benchmark Report v0.2. | [Export](https://siddhant-k-code.github.io/LLMTraceFX/evidence/#export-to-observability-tools) |
| Verify and tune | Deterministic workload matrices graded row by row, your own workload packs, `tune` within one target, and `optimize` only along an approved path. | [Workloads and tuning](https://siddhant-k-code.github.io/LLMTraceFX/workloads/) |
| Compare | `compare` weighs already-collected local and hosted systems within comparable strata, and names a winner only when the evidence separates them. `compare-ab` runs a paired A/B test with engine settings, logprob, speculative decoding and KV cache checks. | [Cross-system comparison](https://siddhant-k-code.github.io/LLMTraceFX/compare/) |
| Compare providers | `verify-provider` checks that hosts of one model return the same quality, and that a host has not changed since a reference run. | [Provider verification](https://siddhant-k-code.github.io/LLMTraceFX/verify-provider/) |
| Audit engines | `audit-engine` checks whether Ollama, LM Studio or mlx-lm loads the context you asked for, reuses its prompt cache, and refuses a prompt that does not fit instead of cutting it. | [Engine audit](https://siddhant-k-code.github.io/LLMTraceFX/engine-audit/) |
| KV-cache truth | `llmtracefx-cache-audit` checks a cache claim against exact token identity, prompt work and output correctness. `make kv-cache-demo` builds and verifies an offline public proof. | [KV-cache truth auditing](https://siddhant-k-code.github.io/LLMTraceFX/cache-audit/) |
| Perf gate | A GitHub Action and the `gate` command fail a pull request on a regression beyond a threshold, and say inconclusive instead of guessing. See [below](#perf-gate-in-ci). | [Perf gate](https://siddhant-k-code.github.io/LLMTraceFX/perf-gate/) |
| Crossover protocols | The preregistered Qwen3-8B vLLM compilation crossover, and its delta for a single Modal L4, which is refused offline. | [Crossover protocols](https://siddhant-k-code.github.io/LLMTraceFX/crossover-protocols/) |
| Modal deployment | `llmtracefx-deploy` plans the pinned GLM-5.3-Flash harness without spending: no deploy, no authentication, no network request. | [Modal deployment](https://siddhant-k-code.github.io/LLMTraceFX/modal-deployment/) |

## Perf gate in CI

Commit baseline `record.json` files for a workload, produce candidate records
in your own job (on the hardware you care about, since hosted runners have no
GPU or Apple silicon), then gate the pull request:

```yaml
- uses: Siddhant-K-code/LLMTraceFX@v1
  with:
    baseline: perf/baseline          # files or directories of record.json
    candidate: output/candidate
    metric: decode_tokens_per_second # or total, prefill, decode, ...
    max-regression: "0.05"           # fail beyond 5% worse
    min-repetitions: "3"
```

The action needs only the standard library, so it installs nothing beyond
Python. It writes a Markdown table to the job summary and exposes `verdict`
(`pass`, `regression`, or `inconclusive`) and `report` (JSON path) as
outputs. Set `fail-on-inconclusive: "false"` to report without failing when
the runs are too few or too noisy to decide. `@v1` follows the latest 1.x
release. Pin a release tag such as `@v1.11.0` or a commit SHA for fully
reproducible CI.

`gate` exits 0 (pass), 1 (regression), or 2 (inconclusive). The
[perf gate guide](https://siddhant-k-code.github.io/LLMTraceFX/perf-gate/)
covers energy metrics, imported benchmark results as inputs, and running the
same check locally.

## Command index

The console scripts below come from `pyproject.toml`.

| Command | Status | Purpose |
| --- | --- | --- |
| `llmtracefx-optimizer` | Current | Evidence collection, deterministic workloads, verification, comparison, tuning, and optimization |
| `llmtracefx-cache-audit` | Current | Exact-token cache reuse, prompt-work, timing, memory, and correctness verification |
| `llmtracefx-deploy` | Current | No-spend planning for the optional Modal GLM-5.3-Flash harness |
| `llmtracefx` | Legacy compatibility | Earlier token trace analyzer |
| `llmtracefx-serve` | Legacy compatibility | Local FastAPI surface for the earlier analyzer |
| `llmtracefx-dashboard` | Legacy compatibility | Earlier Streamlit dashboard; not the current evidence workflow |

Under `llmtracefx-optimizer`, the per-backend collectors are `collect-mlx`,
`collect-api` and `collect-ollama`, and the load sweeps are `sweep-api`,
`sweep-llama-cpp`, `sweep-mlx` and `sweep-ollama`. `verify-provider` compares
providers that serve one model, and `audit-engine` checks what a local engine
silently changes.

Every current script, subcommand and flag is listed in the
[CLI reference](docs/cli/index.md), which is generated from the argparse
parsers; a test fails when it goes stale. It is also on the
[docs site](https://siddhant-k-code.github.io/LLMTraceFX/cli/).
`uv run <script> --help` prints the same information for one command.
The legacy scripts are listed for package inventory only. They need the
`legacy` extra and exit with status 2 and an install hint without it. Do not
assume they implement a side-effect-free `--help` path.

For how LLMTraceFX compares with other benchmarking and observability tools,
see [`docs/ecosystem-gap-analysis.md`](docs/ecosystem-gap-analysis.md). The
planned next features are in its
[roadmap](docs/ecosystem-gap-analysis.md#roadmap-2026-11-29).

## Current status and limitations

- The repository contains synthetic fixtures and interface examples, but no
  real model benchmark result that should be treated as a performance claim.
- MLX collection requires Apple silicon and an existing local model. There is
  no direct CUDA collector; NVIDIA llama.cpp evidence is imported from captured
  output.
- API timing is observed at the client. It cannot expose provider queueing,
  prefill, kernel execution, or server-side clocks. For servers you operate,
  `--server-metrics-url` adds the engine's own window counters. They are
  server-wide, so they are reported only for windows that pass the attribution
  check.
- Tuning is only as sound as the supplied workload, repetitions, provenance,
  and policy. An `inconclusive` outcome is expected when evidence is missing,
  noisy, tied, or fails every constraint.
- Modal planning reduces accidental spend but does not impose a provider-side
  account budget or guarantee a final bill.

The [full list](https://siddhant-k-code.github.io/LLMTraceFX/limitations/)
also covers the canonical real-MLX cache audit, native Qwen MTP, Instruments
tables, and the legacy analyzer and its Modal Make targets.

## Development

```bash
uv sync --locked --extra dev --extra test --extra legacy
uv run pytest
make lint-changed
```

The project supports Python 3.11 through 3.13. The `mlx` extra is installed
only on macOS arm64, and the `modal` extra is optional. Without the `legacy`
extra, pytest skips the four legacy test modules and says so in its header.

The [docs site](https://siddhant-k-code.github.io/LLMTraceFX/) is built
from `docs/` and `zensical.toml` with [Zensical](https://zensical.org/),
pinned in the `docs` extra. `make docs-serve` previews it, and `make docs`
runs the same strict build as CI, which fails on a link to a missing page or
anchor. A push to main deploys it to GitHub Pages.

## Releasing

Releases are batched: `main` ships once a week, or sooner when a roadmap
milestone lands, with notes grouped by area. A release outside that cadence is
only for a regression in the latest release or a security fix, and bumps the
patch version. See [the cadence](docs/releasing.md#cadence).

Publishing a GitHub release for a tag `vX.Y.Z` uploads the package to PyPI,
moves the `v1` tag for the Action, and deploys the evidence viewer Space.
[docs/releasing.md](docs/releasing.md) has the release steps and the one-time
PyPI and Hugging Face setup.

## License

[Apache-2.0](LICENSE)
