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
- [Prompt tokens against the tokenizer](#prompt-tokens-against-the-tokenizer)
- [Statistics](#statistics)
- [Cost](#cost)
- [Trust](#trust)
- [Drift](#drift)
- [Changepoint](#changepoint)
- [Private share](#private-share)
- [On a schedule](#on-a-schedule)
- [Exit codes](#exit-codes)

## Quick start

Generate a matrix. The
[`provider-audit`](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/examples/optimizer/workload-pack-provider-audit.json)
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
same paired analysis for diagnosis. So does each workload category: every
comparison's `by_category` gives the paired `pass` table, the difference and
the sign test per category, and the text report lists them when there are two
or more. These have no verdict and no correction for the number of
categories; a low p in one category says where to look, not that it changed.

Each provider's summary also tallies finish reasons, failure categories, the
HTTP status of each failed request (`http_statuses`; `none` when it failed
without one, as on a timeout or a stream that broke after a 200), the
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
`report --tokenizer` checks each provider's count against the model's own.

## Prompt tokens against the tokenizer

`report --tokenizer` counts each trusted row's prompt locally, with the
model's `tokenizer.json` and chat template, and sets every provider's
reported `prompt_tokens` beside that count. It needs the optional extra
(`uv sync --extra tokenizer`):

```bash
uv run llmtracefx-optimizer verify-provider report \
  --config providers.json \
  --matrix output/verify-matrix/manifest.json \
  --output-dir output/verify \
  --tokenizer zai-org/GLM-5.3
```

`--tokenizer` takes a Hugging Face repo id, a `tokenizer.json` file, or a
directory holding one and the template files. `--tokenizer-revision` pins a
branch, tag or commit of a repo. A local path is read offline. A repo id is
fetched through the Hugging Face cache, and every file comes from the commit
`tokenizer.json` came from; a gated repo needs `hf auth login`, and
`HF_HUB_OFFLINE=1` reads only the cache.

The templates are read where transformers reads them: `chat_template.jinja`
as the default and each `additional_chat_templates/<name>.jinja` under its
name, else the `chat_template` in `tokenizer_config.json`. Rows that offer
tools use the template named `tool_use` when there is one, and the others
use the default. Each row's messages,
the providers file's `system_prompt` and the row's tools are rendered with
the generation prompt, and the text is encoded without adding special tokens,
as vLLM and SGLang count it; the template writes the BOS token when the model
needs one. A chat template is code from the model repo, so it renders in
Jinja's sandbox with the helpers transformers provides, and jinja2 older than
3.1.6, which has known sandbox escapes, is refused.

```text
  prompt tokens against zai-org/GLM-5.3 (commit 3f9a1c0b2d4e), chat template from chat_template.jinja:
    zai: 120/120 match
    openrouter-deepinfra: 0/120 match; every row +9
```

| Pattern | Reading |
| --- | --- |
| `N/N match` | The provider counts as this tokenizer and template do |
| `every row +k` | The server adds, or leaves out, the same text on every request: a default system prompt, a BOS token, a date line |
| `a to b, median m` | The difference varies by row: a different tokenizer or template, or tools rendered differently |

Rows without `prompt_tokens` are listed as not reported. Rows the template
cannot render are not counted, and the report names the first. Nothing here
changes a verdict or the exit code; it is evidence for reading one.
`verify_report.json` carries the section as `tokenizer_reconciliation`: the
tokenizer's name, revision, commit and `tokenizer.json` sha256, the template
files and their sha256, the jinja2 version, and per provider the rows compared,
`exact`, `pattern` (`matches`, `constant_offset` or `varies`), the median,
minimum and maximum difference, and the most common differences.

The local count can differ from a faithful server's in three ways:

- Only `tools` and the generation prompt are passed to the template. A
  provider that turns on a template option, such as `enable_thinking` or
  `reasoning_effort`, renders different text.
- A template that writes today's date counts the date of the report, not of
  the request.
- transformers 5 rebuilds the pre-tokenizer of older Llama tokenizers and can
  count one token fewer after a special token. The report reads
  `tokenizer.json` as written, as transformers 4 and the `tokenizers` library
  do.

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
Shewhart chart; it does not accumulate small changes across runs, which
[`changepoint`](#changepoint) does.

The sign test also treats each flipped row as an independent coin flip. Rows
that fail together, as they can when an endpoint has a bad hour, raise an
alarm more often than alpha. `changepoint` assumes nothing about the rows
inside a run.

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

## Changepoint

`drift` compares this run with one baseline. `changepoint` reads every earlier
run of the same providers file and matrix and asks whether a provider's pass
count changed at some point across them. Put each earlier run's output
directory in one parent directory, then:

```bash
uv run llmtracefx-optimizer verify-provider changepoint \
  --config providers.json \
  --matrix output/verify-matrix/manifest.json \
  --output-dir output/verify-latest \
  --history-dir output/verify-history
```

Each subdirectory of `--history-dir` must be the `--output-dir` of one earlier
run, and is named by its directory name. The runs are put in order by when
their requests were sent, and this run must be the newest. For each provider
it prints every run's pass count and a verdict, and for a change the two runs
it falls between and the pass rate on each side. It writes
`changepoint_report.json` to the output directory, sends nothing and needs no
API key.

| Verdict | Meaning |
| --- | --- |
| `changed_down` | The pass count fell at some point across the runs |
| `changed_up` | The pass count rose at some point across the runs |
| `no_change_detected` | The runs show no change at the level |
| `too_few_runs` | No order of this many runs could reach the level. The text says how many it needs |
| `incomplete` | This run has missing, untrusted or ungraded rows or a row with no readable request time, two runs overlap in time, or an earlier run is not older than this one |
| `unsupported` | This run has no row the provider supports |

The statistic is the standardised CUSUM statistic on each run's pass count.
For every split of the runs into an earlier and a later part, it takes the
difference in mean pass count, scaled for the size of each part, and keeps the
largest. The p-value is the share of orders of the runs that reach a statistic
as large. When a provider did not change, every order of its runs was as
likely as the one observed, so `--alpha` bounds the chance of a false alarm
whatever happens inside each run. Rows that fail together in a bad hour make
one unusual run, not more evidence. `--alpha` (default 0.05) covers both
directions and is split across providers. `--alarm` works as in `drift`.

Only `pass` decides. Each run also lists the rate of every other metric, and
the model name, `served_by`, `system_fingerprint` and route its responses
reported; the text names those that changed from one run to the next. Testing
every metric would add false alarms or need a smaller level for each.

The bound rests on the runs being exchangeable when nothing changed. A slow
trend breaks that too, so a change means the runs are not alike, not that a
single step happened between the two runs named. It also rests on which runs
are read being fixed in advance: choose the window, for example every run
since the baseline, before looking, and do not drop runs because they look
odd. A change that came and went may not show.

With `T` runs, no order can have a p-value below `2 / C(T, floor(T / 2))`, so
a change needs at least this many runs:

| Level per provider | Runs |
| --- | --- |
| 0.05 | 8 |
| 0.025 (alpha 0.05, two providers) | 9 |
| 0.005 | 11 |
| 0.0025 (alpha 0.005, two providers) | 12 |

With fewer, the verdict is `too_few_runs` and the exit code 0.

When the runs are few, or their pass counts repeat, the p-value counts every
distinct order and is exact (`method: exact`). Otherwise it draws at least
9,999 random orders, and at least 100 divided by the level, and reports
`(1 + hits) / (draws + 1)`, which keeps the bound (`method: monte_carlo`). The
draws use a fresh seed each time, which the report records. `--seed` reruns a
report with that seed; it is for reproducing one only, since a seed chosen
after seeing the result voids the bound.

A run whose rows for a provider are missing, untrusted or ungraded, or lack a
readable request time, is left out of that provider's runs and listed with the
reason. The same in this run makes the provider `incomplete`. So do two runs
whose requests overlap in time, which is what a copy of a run, or a run
resumed from one, contains, since it would count the same answers twice.

## Private share

The matrix's prompts are the rows every provider answers. Once they are
published, an endpoint that recognises them can answer them differently from
other traffic, for example by sending them to a better deployment. A private
share keeps some of the workloads unpublished until the run is over, and
`report` checks whether a candidate did better on the published ones.

The private workloads must never have been published, so this needs a
workload pack of your own: every prompt in a pack from this repository is
public already. Before the run, commit into the run's output directory:

```bash
uv run llmtracefx-optimizer verify-provider commit \
  --matrix output/verify-matrix/manifest.json \
  --output-dir output/verify-run \
  --salt-file private/verify.salt
```

`commit` draws a random 32-byte salt into `--salt-file`, readable by its owner
only, and puts the workloads whose HMAC-SHA256 under the salt is smallest in
the private share, half of them by default (`--private-share`). It writes
`commitment.json`, which holds the SHA-256 of the salt, the matrix and the
size of the private share, and lists the public workloads, and prints the
commitment. It refuses an output directory that already holds rows. Then:

1. Publish the commitment, and only the public workloads' prompts. Keep the
   salt file, the matrix and the output directory private, since the matrix
   and the providers' rows hold every prompt.
2. Run `run` as usual, then report with the salt:

   ```bash
   uv run llmtracefx-optimizer verify-provider report \
     --config providers.json \
     --matrix output/verify-matrix/manifest.json \
     --output-dir output/verify-run \
     --salt-file private/verify.salt
   ```

3. Once you no longer need the private workloads, publish the salt and the
   matrix. Anyone can then check the commitment:

   ```bash
   printf 'llmtracefx verify-provider private share v1\nsalt %s\nmatrix %s\nprivate_workloads %s\n' \
     "$(cat verify.salt)" "$(shasum -a 256 < manifest.json | cut -d' ' -f1)" 4 |
     shasum -a 256
   ```

   where `4` is `private_workloads` from `commitment.json`, and recompute
   the split with `report --salt-file`.

For a later run of the same matrix before the reveal, commit into its new
output directory with the same salt file. The commitment is the same, so the
one already published covers it.

`report` checks the salt and the matrix against `commitment.json` and refuses
a commitment written after any row was sent. For each candidate it adds two
verdicts, one on `pass` and one on coverage. On `pass`:

| Verdict | Meaning |
| --- | --- |
| `public_better` | Against the reference, the candidate passed the public workloads more often than the private ones, past the level |
| `not_detected` | No such difference at the level |
| `too_few_workloads` | No split of this many workloads could reach the level |
| `unsupported` | One of the shares has no row both providers graded |

The statistic is the sum, over the private workloads, of the candidate's
passes minus the reference's, on the rows both graded. A row the provider
answered with an error, or did not answer in time, is graded as a fail, so it
counts here. The salt was drawn at random, so if the candidate could not tell
the shares apart, every choice of which workloads are private was as likely
as the one made. The one-sided p-value is the share of those choices whose
sum is as low as the observed one. When the choices are few enough the
p-value counts every one (`method: exact`); otherwise it draws random choices
as `changepoint` does, with the seed the report records and `--seed` to
reproduce it.

A row drops out of that test when the candidate has no grade for it: it is
`missing` because the run stopped before sending it, it is `untrusted`, or
the grader could not score its answer. A candidate that recognised the public
prompts could leave private rows that way rather than answer them worse. So
for each workload `report` also counts the rows the reference graded and the
candidate did not, and runs the same test on those counts, one-sided for more
of them in the private share. Its verdict is in `coverage`:

| Coverage verdict | Meaning |
| --- | --- |
| `public_better` | The candidate left more of the private workloads' rows ungraded than the public ones', past the level |
| `not_detected` | No such difference at the level |
| `too_few_workloads` | No split of this many workloads could reach the level |
| `unsupported` | One of the shares has no row the reference graded |
| `all_graded` | The candidate graded every row the reference graded, so there is nothing to test |

`private_share.public_better` lists the candidates flagged on `pass`, and
`public_better_coverage` those flagged on coverage. `--alpha` (default 0.05)
is split by Bonferroni across the tests: the `pass` test of every candidate,
and the coverage test of every candidate that left a row ungraded. Which rows
a candidate left ungraded does not depend on the split, so choosing the tests
this way keeps each one calibrated. When every row was graded, each candidate
is tested at `alpha / candidates`, as before.

The bound holds only if the salt was drawn once, before any answer was seen,
and the split not redrawn until it looked a certain way; publishing the
commitment before the run is what shows that. It compares the candidate with
the reference, so it finds a candidate that treats the public prompts better
than the reference does, not one that both treat alike. It needs enough
workloads: with half of them private, the smallest p-value is
`1 / C(m, m/2)`, and `commit` warns when that is above 0.05.

| Level per test | Workloads |
| --- | --- |
| 0.05 | 6 |
| 0.025 (alpha 0.05, two tests) | 8 |
| 0.005 | 10 |
| 0.0025 (alpha 0.005, two tests) | 11 |

`verify_report.json` names no private workload, even where `--tokenizer`
could not count one of its rows, so it can be published with the commitment.

## On a schedule

[`examples/workflows/verify-provider-drift.yml`](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/examples/workflows/verify-provider-drift.yml)
runs both checks weekly in GitHub Actions. It runs every provider under
`--max-cost-usd` and keeps each run as an artifact. `drift` compares the run
with the one named by the repository variable `VERIFY_PROVIDER_BASELINE_RUN_ID`,
and `changepoint` reads every finished run on the same branch since that one
whose artifact has not expired. Each check runs at alpha 0.005, so a run
raises a false alarm with probability at most 0.01, under each check's
assumptions. On a change it opens an issue labelled `provider-drift`, or
comments on the open one, with the reports and links to the runs. The file's
header lists the setup.

With two providers at 0.005, `changepoint` needs 12 runs, about three months
of weekly runs. Artifacts expire after 90 days by default, which keeps about
13 runs in the window; run it more often for a longer one. A change keeps
showing until the baseline variable moves past it, and moving the variable
restarts the window, so move it once you have dealt with the change. Before
the baseline's artifact expires, point the variable at a newer run.

## Imported vendor verifier results

Some model vendors publish their own provider verifier. `import
k2-vendor-verifier` reads the output of MoonshotAI's
[K2-Vendor-Verifier](https://github.com/MoonshotAI/K2-Vendor-Verifier) (K2VV)
tool-call check, and `report --imported` prints it below the report:

```bash
uv run llmtracefx-optimizer import k2-vendor-verifier results.jsonl \
  --provider acme \
  --summary summary.json \
  --reference official_results.jsonl \
  --output output/acme-k2vv.json

uv run llmtracefx-optimizer verify-provider report \
  --config providers.json \
  --matrix output/verify-matrix/manifest.json \
  --output-dir output/verify \
  --imported output/acme-k2vv.json
```

LLMTraceFX did not send these requests or grade the answers. The artifact's
kind is `llmtracefx.imported_provider_check`, so `gate` refuses it, and
`report` prints it under its own heading. It is not paired with the report's
rows or tested, and it never changes a verdict or the exit code.
`verify_report.json` holds it under `imported_provider_checks`, with the
artifact's file name and sha256.

The importer reads the files `tool_calls_eval.py` writes, from its first
version (`6c803a0`) to `8f2ec3b`, the latest change to it at the time of
writing. It refuses a record or summary with keys outside those versions. K2VV
does not record which provider it tested, so `--provider` names it. The import
is refused if:

- a record's `hash` is not the md5 K2VV takes of its request, or its
  `finish_reason` is not the one in its response, because the record was
  edited;
- the records are not sorted by `data_index` with one per index. K2VV rewrites
  the file that way when a run finishes, so this run did not finish. Rerun K2VV
  with `--incremental` to finish it;
- the file mixes models, or chat requests with `--use_raw_completions`
  prompts;
- `--summary` disagrees with the records on any count or on token usage, or
  has no `eval_finished_at`. K2VV writes the summary when a run starts and
  again when it finishes, and an `--incremental` rerun with nothing left to
  send leaves the start-of-run summary.

LLMTraceFX recounts everything from the records, following K2VV's
`compute_summary`, so the counts are `derived`. Each answer's status, finish
reason and schema check are K2VV's (`imported_reported`). `schema_accuracy` is
`successful_tool_call_count / finish_tool_calls`. Only `--summary` shows that
no request is missing, so `completeness` says whether it was checked.

`--reference` takes the results of a second run of the same samples, usually
against the vendor's own API, and adds K2VV's tool-call trigger similarity.
Rows are paired by `data_index` and must have sent the same messages, tools
or prompt; the model, `temperature`, `max_tokens` and `stream_options` may
differ, because K2VV sets them per run.

| Provider | Reference | Counted as |
| --- | --- | --- |
| `tool_calls` | `tool_calls` | true positive |
| `tool_calls` | anything else | false positive |
| anything else | `tool_calls` | false negative |
| anything else | anything else | true negative |

Precision is `tp / (tp + fp)`, recall `tp / (tp + fn)`, and F1
`2 tp / (2 tp + fp + fn)`, the harmonic mean of the two wherever that is
defined. K2VV publishes no script for this comparison, so how to count a
failed request is LLMTraceFX's choice: a pair where either run has no finish
reason is left out of the table and counted beside it, so a provider that
fails the requests it would answer differently shows up there. Rows only one
run has are counted too.

The README's thresholds (an F1 of at least 73% for `kimi-k2-thinking` and 80%
for `kimi-k2-0905-preview`) are not applied, and no interval is given: two runs
against the same API can answer differently when they sample, so F1 carries
run-to-run noise that one pair of runs cannot measure. Read it beside the
vendor's published numbers for the same model. K2VV has no license file, so the tests use synthetic records in its
format.

## Exit codes

| Command | 0 | 1 | 2 |
| --- | --- | --- | --- |
| `run` | Every row has an answer | Bad input, a refused run, or a row that could not be sent | `--dry-run` found a blocker |
| `report` | No candidate is `degraded` or, with `--salt-file`, `public_better` on `pass` or coverage | Bad input | A candidate is `degraded`, or `public_better` on `pass` or coverage |
| `commit` | The commitment was written, or is already there | Bad input, or rows already in the output directory | |
| `drift` | No provider drifted | Bad input, or a provider is `incomplete` | A provider drifted, as `--alarm` defines it |
| `changepoint` | No provider changed, or there are too few runs to tell | Bad input, or a provider is `incomplete` | A provider changed, as `--alarm` defines it |
