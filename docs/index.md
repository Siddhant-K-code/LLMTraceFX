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

| Guide | What it answers |
| --- | --- |
| [Compare providers that serve one model](verify-provider.md) | Do two hosts of the same model return the same quality, and did a host change since the reference run? |
| [Load sweeps, goodput and scheduling diagnostics](load-sweeps.md) | How do latency and goodput change with concurrency, and what does the server report while it is loaded? |
| [Audit what a local engine silently changes](engine-audit.md) | Does Ollama, LM Studio or mlx-lm load the context you asked for, reuse its prompt cache, and refuse a prompt that does not fit instead of cutting it? |
| [KV-cache truth auditing](cache-audit.md) | Did a prefix-cache hit really skip prompt work, and is the output still correct? |
| [vLLM KV-cache truth runbook](VLLM_KV_TRUTH_RUNBOOK.md) | How do you collect and verify a KV-truth bundle from a real vLLM server? |

## Reference

The [CLI reference](cli/index.md) is generated from each command's argparse
parser, so it lists exactly the subcommands and flags this version accepts.

The [README](https://github.com/Siddhant-K-code/LLMTraceFX#readme) still holds
the full capability list, measurement paths, the perf gate for CI, and the
Modal deployment harness. The [design system](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/DESIGN.md)
describes the brand and report styling.

## Project

- [Ecosystem gap analysis](ecosystem-gap-analysis.md): what other tools do and
  the roadmap that follows from it.
- [Releasing](releasing.md): how a version is cut and published.
- [Issues](https://github.com/Siddhant-K-code/LLMTraceFX/issues) for bug
  reports and feature requests.
