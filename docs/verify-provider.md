# Compare providers that serve one model

The same open-weight model is often served by several endpoints: the model
vendor's own API, inference providers, and routers in front of them. They can
differ in quantization, context limit, chat template, tool-call parsing and
default sampling, and those differences show up as answers that fail where the
vendor's do not. Vendors publish their own checkers for this
([MoonshotAI/K2-Vendor-Verifier](https://github.com/MoonshotAI/K2-Vendor-Verifier),
[MoonshotAI/Kimi-Vendor-Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier),
[MiniMax-AI/MiniMax-Provider-Verifier](https://github.com/MiniMax-AI/MiniMax-Provider-Verifier)),
each for its own models.

`verify-provider` does the same for any model and any OpenAI-compatible
endpoint. It sends the same matrix rows to a reference endpoint and to one or
more candidates, with sampling pinned once for all of them. It then pairs the
answers row by row and reports, for each candidate, an interval for the
difference in pass rate and a verdict against a margin you choose before the
run.

A verdict detects a change in behaviour. It never proves which model or
weights an endpoint serves.

- [Quick start](#quick-start)
- [The providers file](#the-providers-file)
- [Rows, order and resume](#rows-order-and-resume)
- [Metrics](#metrics)
- [Statistics](#statistics)
- [Cost](#cost)
- [Trust](#trust)
- [Drift](#drift)
- [Exit codes](#exit-codes)
- [Not yet covered](#not-yet-covered)

## Quick start

Generate a matrix. The
[`provider-audit`](../examples/optimizer/workload-pack-provider-audit.json)
pack checks long context, schema-valid JSON and function calls, which are
where providers most often differ:

```bash
uv run llmtracefx-optimizer workloads generate-matrix \
  --model-id z-ai/glm-5.3 \
  --model-family glm \
  --workload-pack examples/optimizer/workload-pack-provider-audit.json \
  --output-dir output/verify-matrix
```

Write a providers file, `providers.json`:

```json
{
  "schema_version": 1,
  "model_id": "z-ai/glm-5.3",
  "reference": "zai",
  "sampling": {"temperature": 0, "seed": 7},
  "providers": [
    {
      "label": "zai",
      "profile": "z.ai",
      "model_id": "glm-5.3",
      "price_per_million": {"input": 0.6, "output": 2.2}
    },
    {
      "label": "openrouter-deepinfra",
      "profile": "openrouter",
      "routing": {"order": ["deepinfra"], "allow_fallbacks": false},
      "price_per_million": {"input": 0.6, "output": 2.2}
    }
  ]
}
```

The prices above are placeholders. Copy each provider's current price.

Check the plan and the worst-case cost without sending anything, then run and
report:

```bash
uv run llmtracefx-optimizer verify-provider run \
  --config providers.json \
  --matrix output/verify-matrix/manifest.json \
  --output-dir output/verify \
  --dry-run

uv run llmtracefx-optimizer verify-provider run \
  --config providers.json \
  --matrix output/verify-matrix/manifest.json \
  --output-dir output/verify \
  --max-cost-usd 2

uv run llmtracefx-optimizer verify-provider report \
  --config providers.json \
  --matrix output/verify-matrix/manifest.json \
  --output-dir output/verify
```

`report` prints a table and writes `output/verify/verify_report.json`. It
sends nothing and needs no API key.

Both subcommands take `--run-id`, `--category` and `--context-tier` to select
rows, the same filters `workloads run-api` takes.

## The providers file

The file is JSON, or YAML with the `yaml` extra installed. Unknown keys are
refused.

| Key | Required | Meaning |
| --- | --- | --- |
| `schema_version` | yes | `1` |
| `model_id` | no | Default `model_id` for providers that do not set one |
| `reference` | no | Label of the reference provider; defaults to the first listed |
| `sampling.temperature` | yes | Sent to every provider |
| `sampling.top_p`, `sampling.seed`, `sampling.reasoning_effort` | no | Sent to every provider when set |
| `system_prompt` | no | Sent to every provider when set |
| `providers` | yes | At least two entries: the reference and one candidate |

Each provider entry:

| Key | Meaning |
| --- | --- |
| `label` | 1 to 64 lower-case letters, digits, `.`, `_` or `-`. Unique. Names the provider's output directory |
| `profile` | `openrouter` or `z.ai`; supplies `provider`, `endpoint` and `api_key_env` |
| `provider`, `endpoint`, `api_key_env` | Set directly when there is no profile, or to override it |
| `model_id`, `model_revision` | The model as this provider names it |
| `routing` | OpenRouter provider routing: `order`, `allow_fallbacks`, `require_parameters` |
| `price_per_million` | `{"input": ..., "output": ...}` in USD, used only to bound the cost |

Sampling keys inside a provider entry are refused. A comparison in which two
providers sampled differently measures the sampling, not the deployment, and
unpinned sampling is a known source of false alarms in vendor verifiers.

`api_key_env` names the environment variable that holds the key, as
`workloads run-api --api-key-env` does. A key pasted into any field of the
providers file, or into a path, is refused before anything is written, and no
message repeats it.

To measure run-to-run noise, list the reference endpoint twice under two
labels. Its verdict against itself shows what a clean result looks like.

## Rows, order and resume

Only autoregressive rows are sent. Native-MTP rows need a local model and are
left out.

Rows are interleaved across providers: row 1 to every provider, then row 2,
and so on. A slow change over the run, such as a provider redeploying, then
affects every provider alike instead of one.

Each provider's rows go under `<output-dir>/providers/<label>/`, in the same
layout `workloads run-api` writes. Running `run` again skips rows whose
artifact set is complete and whose hashes match, and retries rows that failed.
`--provider LABEL` runs only the named providers. `--no-resume` sends every
row again.

`run` exits 0 once every row has an answer, even when a provider returned an
error, because a provider error is a measurement. The report counts the latest
attempt of each row.

## Metrics

| Metric | Meaning |
| --- | --- |
| `pass` (primary) | The row's own grader passed the answer. A provider error fails it |
| `request_succeeded` | The provider returned a complete answer, not an error |
| `not_truncated` | The answer did not stop at `max_tokens`; answered rows only |
| `tool_call_triggered` | A `tool_call` row was answered with a tool call |
| `tool_call_schema_valid` | The first tool call names a declared tool and its arguments satisfy that tool's schema; expected values are not checked |

Only `pass` decides the verdict and the exit code. The other metrics get the
same paired analysis for diagnosis.

Each provider's summary also tallies finish reasons, failure categories, the
model name each response reported, tripped
[stream conformance](load-sweeps.md#stream-conformance) rules, and the cost
the provider reported. It also tallies where each response says it was served:
`served_by` counts the upstream host a router names in the response's
`provider` field (OpenRouter does), `system_fingerprints` counts the backend
configuration fingerprint, and `route_headers` counts region headers (Azure
OpenAI's `x-ms-region`). A candidate whose rows were served by several hosts,
or whose fingerprint changed mid-run, was not one fixed backend. These are the
provider's own claims, redacted like the rest of the evidence; the text report
lists the three most common values per provider with control characters
escaped. For each candidate the report compares prompt token
counts with the reference's, row by row. The same prompt through the same
model and chat template tokenizes to the same count, so a persistent
difference points at a different tokenizer, template or injected system text.

## Statistics

Every provider answers the same rows, so each row gives a pair of outcomes,
candidate and reference. The pairs fill a 2x2 table:

|  | reference passed | reference failed |
| --- | --- | --- |
| candidate passed | e | f |
| candidate failed | g | h |

The difference is `(f - g) / n`, candidate minus reference. Its interval is
Newcombe's method 10 (Statistics in Medicine 17:2635-2650, 1998), which
combines Wilson intervals for the two pass rates with a correction for their
correlation. The tests check every method 10 interval in the paper's Table
III. The simpler Wilson combination (method 8) collapses to a zero-width
interval when every pair agrees, which would call two providers equivalent
after a handful of rows.

The verdict is a two one-sided tests (TOST) decision on the `1 - 2 * alpha`
interval against the margin:

| Verdict | When |
| --- | --- |
| `equivalent_within_margin` | The interval lies inside `(-margin, +margin)` |
| `degraded` | The interval lies below `-margin`, and the exact sign test agrees |
| `exceeds_reference` | The interval lies above `+margin`, and the exact sign test agrees |
| `inconclusive` | Anything else. The report adds how many pairs would decide it if the observed proportions held |
| `unsupported` | No trusted pairs |

The interval is approximate. With a handful of rows it alone would call a
difference more often than alpha, so `degraded` and `exceeds_reference` also
need the exact sign test on the discordant rows, where one provider passed and
the other failed, to reject "no difference" at alpha divided by the number of
candidates. The sign test is exact at any number of rows: for a candidate that
behaves like the reference, each of the two verdicts comes up with probability
at most that. Calling a difference takes rows. At alpha 0.05, with no row
flipping the other way, at least 5 rows must flip one way with one candidate,
and 6 with two or three. Each metric in `verify_report.json` carries its
`sign_test_p_value`, one-sided toward the more common kind of discordant row,
and the text prints it.

In 1.49.0 and 1.50.0, `report` read these two verdicts off the interval alone,
so as few as three rows failing on the candidate and passing on the reference
were called `degraded` and exited 2. Such runs now say `inconclusive`, with
the number of pairs that would decide it.

`--margin` (default 0.05, 5 percentage points) and `--alpha` (default 0.05)
belong to the question, not the data. Choose them before the run. With
several candidates, alpha is split across them (Bonferroni), so each interval
is wider than it would be for one candidate.

Equivalence takes more rows than people expect. At the defaults, when both
providers pass every row, about 52 pairs are needed. When one row in ten is
discordant, split evenly, about 130 are. Repeat the matrix with more context
tiers or a larger pack to reach that.

## Cost

With `price_per_million` set, `run` prints a worst-case cost for the rows it
would send: a conservative upper bound on the input tokens of each prompt at
the input price, plus `max_tokens` at the output price. Rows that resume would
skip cost nothing. `--max-cost-usd` refuses to start when the bound exceeds
it, or when a provider with rows to send has no price.

`--dry-run` prints the same plan, writes `verify_plan.json`, and sends
nothing. It exits 2 when something would stop the real run: an unset key, or
a bound over `--max-cost-usd`.

## Trust

`report` reads a row only when its artifacts pass the same integrity checks
resume applies and its recorded binding hash matches the one the current
providers file and matrix produce. Rows recorded under an edited providers
file, a changed prompt or a different endpoint are counted as `untrusted`,
never mixed into the comparison. Each provider's summary counts its
`trusted`, `missing`, `untrusted` and `unsupported` rows.

## Drift

`report` compares providers with each other in one run. `drift` compares each
provider with itself in an earlier run, the baseline. Run the same providers
file and matrix again later into a new output directory, then:

```bash
uv run llmtracefx-optimizer verify-provider drift \
  --config providers.json \
  --matrix output/verify-matrix/manifest.json \
  --output-dir output/verify-later \
  --baseline-dir output/verify
```

For each provider it prints the pass rate in the baseline and in this run, how
many rows newly fail and newly pass, and a verdict. It writes
`drift_report.json` to the output directory, sends nothing and needs no API
key.

Rows pair by run id, so the statistics are those of `report`, with this run as
the candidate and the baseline as the reference. A change is called only when
two tests agree:

| Verdict | Meaning |
| --- | --- |
| `drifted_down` | The interval lies below `-margin`, and the exact sign test on the rows that flipped rejects "nothing changed" |
| `drifted_up` | The same, above `+margin` |
| `within_margin` | The interval lies inside `(-margin, +margin)` |
| `inconclusive` | Anything else. The report adds how many pairs would decide it |
| `incomplete` | Rows are missing, untrusted or ungraded in either run, or this run's rows are not newer than the baseline's |
| `unsupported` | No row has a trusted answer in both runs |

The sign test is exact at any number of rows. The interval is not: with a
handful of rows it alone would raise false alarms more often than alpha.
`--alpha` (default 0.05) is split across both directions and every provider,
so when no provider changed, one check raises an alarm with probability at
most alpha. Only `pass` decides. The other metrics are listed for diagnosis,
so adding metrics adds no false alarms. Confirming a change takes rows: with
two providers at alpha 0.05, at least 7 rows must flip the same way, and at
alpha 0.01, at least 9.

That bound holds for each check, averaged over how the baseline came out. It
is not a bound over a schedule. Every check shares one baseline, so a baseline
that came out unusually well or badly can raise alarms on several checks in a
row. Use a smaller alpha for frequent checks, and when an alarm looks wrong,
run again and record a new baseline. This is a fixed-baseline check, like a
Shewhart chart; it does not accumulate small changes across runs.

`--alarm any` (the default) exits 2 on `drifted_down` or `drifted_up`, since a
provider that got better has changed too. `--alarm down` exits 2 only on
`drifted_down`.

Evidence drift cannot check is never read as no change. Missing or untrusted
rows in either run make a provider `incomplete`, as do rows whose grader
raised an error and so have no pass value. So do rows of this run
collected no later than the baseline's last row, which is what a copy of the
baseline, or a run resumed from one, contains. Rows recorded by another
LLMTraceFX version may hash differently and count as untrusted, so pin the
version a baseline was recorded with.

Each provider also lists the model name, `served_by`, `system_fingerprint` and
route its responses reported in both runs, and the text names those that
changed. A new fingerprint with an unchanged pass rate is still worth a look.

### On a schedule

[`examples/workflows/verify-provider-drift.yml`](../examples/workflows/verify-provider-drift.yml)
runs this weekly in GitHub Actions. It runs every provider under
`--max-cost-usd`, keeps each run as an artifact, and compares it with the run
named by the repository variable `VERIFY_PROVIDER_BASELINE_RUN_ID` at alpha
0.01. On a drift it opens an issue labelled `provider-drift`, or comments on
the open one, linking both runs. The file's header lists the setup. Artifacts
expire, after 90 days by default, so point the variable at a newer run before
the baseline's does.

## Exit codes

| Command | 0 | 1 | 2 |
| --- | --- | --- | --- |
| `run` | Every row has an answer | Bad input, a refused run, or a row that could not be sent | `--dry-run` found a blocker |
| `report` | No candidate is `degraded` | Bad input | A candidate is `degraded` |
| `drift` | No provider drifted | Bad input, or a provider is `incomplete` | A provider drifted, as `--alarm` defines it |

## Not yet covered

These are planned in
[#220](https://github.com/Siddhant-K-code/LLMTraceFX/issues/220):

- The rows are public. An endpoint that recognises them could answer them
  differently from other traffic. A salted private partition with a published
  commitment will make that harder.
- Prompt token counts are compared between providers but not yet reconciled
  against the local tokenizer and chat template.

Planned in [#226](https://github.com/Siddhant-K-code/LLMTraceFX/issues/226):

- `drift` compares each run with one baseline. Accumulating evidence across a
  history of runs, as CUSUM does, would catch a small lasting change sooner.
