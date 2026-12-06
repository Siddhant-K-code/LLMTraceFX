# LLMTraceFX

**Measure what happened. Verify that it was correct. Optimize only what the
evidence supports.**

LLMTraceFX is an evidence-first inference toolkit for local models and
OpenAI-compatible streaming APIs. It collects measurements into one canonical
schema, checks model output with deterministic workloads, and recommends a
configuration only when it satisfies an explicit policy.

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
`pip install llmtracefx` also works, and
`uvx --from llmtracefx llmtracefx-optimizer --help` runs one command without
installing.

## First run

The [Quickstart](https://github.com/Siddhant-K-code/LLMTraceFX#quickstart)
needs no API key, model download, network request, or accelerator. It audits
the environment, materializes a deterministic workload plan, and writes an
inspectable API request plan from a clone of the repository.

## Guides

### Measure

| Guide | What it answers |
| --- | --- |
| [Evidence, collection and export](evidence.md) | What does a record contain, which collectors write one, and how do you send it to OpenTelemetry, Perfetto or llm-d? |
| [Measure](measure.md) | How do you collect from a local MLX model, an OpenAI-compatible API or Ollama, and what does the server report for the same request? |
| [Trace replay](trace-replay.md) | How does an endpoint behave under a published arrival trace such as Mooncake, BurstGPT or AIPerf? |
| [Instruments and GPU energy](hardware-evidence.md) | What do Apple Instruments, NVML and amdsmi record for a run? |
| [Load sweeps, goodput and scheduling diagnostics](load-sweeps.md) | How do latency and goodput change with concurrency, and what does the server report while it is loaded? |
| [Ollama metrics exporter](ollama-exporter.md) | How do you get Prometheus or OTLP metrics from Ollama, which serves none, from Ollama's own timers? |
| [Import results from other benchmark tools](importers.md) | Can results from vLLM bench, AIPerf, GuideLLM, SGLang, trtllm-bench or llama-bench be checked and compared without rerunning them? |

### Verify and compare

| Guide | What it answers |
| --- | --- |
| [Workloads, tuning and optimization](workloads.md) | Did the model get each task right, and which configuration does the evidence support? |
| [Cross-system comparison](compare.md) | How do local and hosted systems compare on the same workload, and did a change help in a paired A/B test? |
| [Compare providers that serve one model](verify-provider.md) | Do two hosts of the same model return the same quality, and did a host change since the reference run? |
| [Audit what a local engine silently changes](engine-audit.md) | Does Ollama, LM Studio or mlx-lm load the context you asked for, reuse its prompt cache, and refuse a prompt that does not fit instead of cutting it? |
| [Perf gate](perf-gate.md) | Did a pull request make inference slower, beyond run-to-run noise? |

### KV-cache truth

| Guide | What it answers |
| --- | --- |
| [KV-cache truth auditing](cache-audit.md) | Did a prefix-cache hit really skip prompt work, and is the output still correct? |
| [vLLM KV-cache truth runbook](VLLM_KV_TRUTH_RUNBOOK.md) | How do you collect and verify a KV-truth bundle from a real vLLM server? |

### Research protocols

| Guide | What it answers |
| --- | --- |
| [Crossover protocols](crossover-protocols.md) | How are the preregistered vLLM compilation crossover and its Modal L4 delta run and refused? |
| [Modal deployment](modal-deployment.md) | What would the pinned GLM-5.3-Flash harness cost, without spending anything to find out? |

## Reference

The [CLI reference](cli/index.md) is generated from each command's argparse
parser, so it lists exactly the subcommands and flags this version accepts.
The [design system](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/DESIGN.md)
describes the brand and report styling.

## Project

- [Current status and limitations](limitations.md): what LLMTraceFX
  does not measure or claim.
- [Ecosystem gap analysis](ecosystem-gap-analysis.md): what other tools do and
  the roadmap that follows from it.
- [Releasing](releasing.md): the release cadence, and how a version is cut and published.
- [Issues](https://github.com/Siddhant-K-code/LLMTraceFX/issues) for bug
  reports and feature requests.
