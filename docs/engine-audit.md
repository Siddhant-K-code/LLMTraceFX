# Audit what a local engine silently changes

A local inference engine can change a request without saying so. Ollama
loads a model with a context length other than the one requested when the
request asks for more than the model was trained on, and cuts a prompt that
does not fit to about half the context, keeping the end, while it answers
HTTP 200 with `done_reason` `stop`
([ollama/ollama#14259](https://github.com/ollama/ollama/issues/14259)). Only
the server log says so. A prompt cache can be reported as used while every
token is computed again. Nothing in the response shows any of this.

`audit-engine` sends a few measured requests to one model on one engine and
reports, for each claim below, whether its effect was observed. It runs
against Ollama for now; LM Studio and mlx-lm are planned
([#222](https://github.com/Siddhant-K-code/LLMTraceFX/issues/222)).

- [Quick start](#quick-start)
- [Probes](#probes)
- [Sizing prompts](#sizing-prompts)
- [Outcomes and reasons](#outcomes-and-reasons)
- [The report](#the-report)
- [Exit codes](#exit-codes)

## Quick start

```bash
uv run llmtracefx-optimizer audit-engine \
  --engine ollama \
  --model qwen2.5:0.5b \
  --num-ctx 2048 \
  --output-dir output/engine-audit
```

On Ollama 0.35.1 this prints:

```text
Engine audit: ollama 0.35.1 at http://127.0.0.1:11434
Model: qwen2.5:0.5b (digest a8b0c5157701)
Context: requested 2048, loaded 2048 (GET /api/ps), trained 32768 (POST /api/show)
Calibration: prompt tokens = 78.0 + 18.000 per record (3 requests, worst residual 0.0%)

config_echo   observed      requested 2048, the server loaded 2048
prefix_cache  observed      warm/cold TTFT 0.10 (9 vs 89 ms, median of 3 pairs); the server reports 100% of the warm prompt cached
context_fit   observed      sent about 1734 prompt tokens into a 2048-token context; the server evaluated 1734; the model recalled the code at the start of the prompt
overflow      NOT OBSERVED  sent about 3084 prompt tokens into a 2048-token context; the server evaluated 1026 and answered HTTP 200 with done_reason 'stop', without flagging the cut; the model did not recall the code at the start of the prompt
                            Remedy: send truncate: false in the request body so Ollama refuses an over-long prompt with HTTP 400, or raise num_ctx (OLLAMA_CONTEXT_LENGTH sets the server default)

1 claim not observed (exit 2).
Report: output/engine-audit/engine_audit.json
```

`--endpoint` defaults to `http://127.0.0.1:11434`. Without `--num-ctx` the
audit checks the context the server picks by itself, which on Ollama
depends on the memory available and on `OLLAMA_CONTEXT_LENGTH`. A small
`--num-ctx` such as 2048 keeps the overflow probe short; the truncation
behaviour it finds does not depend on the size. `--probe` (repeatable)
runs a subset.

Every request sends the same options (`num_ctx`, `num_predict` 16,
`temperature` 0, `seed` 0), because a different `num_ctx` makes Ollama
reload the model and the load would land inside a measurement. A warm-up
request loads the model first; its `load_duration` is recorded.

## Probes

| Probe | Claim | How it is checked |
| --- | --- | --- |
| `config_echo` | The model runs with the context length the request asked for | `context_length` of the model's entry in `GET /api/ps` against `--num-ctx`, with the trained maximum from `POST /api/show` (`<architecture>.context_length`) |
| `prefix_cache` | A repeated prompt is read from the prompt cache, not recomputed | `--pairs` (default 3) cold and warm runs of the same prompt, each pair with a new prompt. The median warm/cold time to first token, measured by the client, decides. The server's `prompt_eval_cached_count` is a cross-check |
| `context_fit` | A prompt that fits the context is evaluated in full | A prompt of 85% of the context; `prompt_eval_count` against the calibrated size |
| `overflow` | A prompt longer than the context is refused or flagged, not silently cut | A prompt of 150% of the context. HTTP 400, 413 or 422 with an error naming the context length or size is a refusal. A success that evaluated less than the prompt is a silent cut |

The client's time to first token decides `prefix_cache` because it does not
depend on what the server reports: Ollama's `prompt_eval_cached_count`
arrived in 0.33.3
([ollama/ollama#17943](https://github.com/ollama/ollama/pull/17943)), and
server-side rates have mixed cached and uncached work before
([ollama/ollama#18948](https://github.com/ollama/ollama/issues/18948)). The
prompt is capped at 60% of the context and at 2048 tokens, enough for the
prefill to show.

Each prompt opens with a random 12-digit session number and an access code,
then numbered filler records, then asks for the code. The session number
keeps one prompt from being served from another's cache. The code sits at
the start, so a model that answers without it lost the front of its prompt;
the report records whether it was recalled as supporting evidence, never as
the deciding signal, since a small model can miss it anyway. Prompts are
recorded as SHA-256 hashes only.

`truncate: false` at the top level of the request body makes Ollama 0.35.1
answer HTTP 400 for an over-long prompt instead of cutting it. The
OpenAI-compatible `/v1` routes ignore `num_ctx`, so the audit uses the
native `/api/chat`. Truncation has been reported on other routes too, even
with truncation turned off
([ollama/ollama#19492](https://github.com/ollama/ollama/issues/19492)), so
the audit measures what was evaluated rather than trusting a setting.

## Sizing prompts

The sized probes need prompts of a known number of tokens, and the chat
template and tokenizer are the engine's. The audit measures them: it sends
prompts of 2 and 8 filler records, fits `prompt_eval_count` as a line in
the number of records, and adds a third point near 45% of the context or
`--max-prompt-tokens`, whichever is smaller (5 records when that is not
above 8), to test the fit. The fit must stay within 2%
of every point, or the sized probes are `inconclusive` with reason
`calibration_nonlinear`.

The session number is decimal because common tokenizers split a run of
digits by its length alone, so every prompt costs the same number of
tokens. Random hex varied by up to four tokens a prompt on qwen2.5.

No request after the warm-up goes over `--max-prompt-tokens` (default
65536). A probe that would is `inconclusive` with reason `over_prompt_cap`
and sends nothing. The calibration is held to the cap too: the warm-up
holds one record, and since every token of the ASCII prompt covers at least
one character, a record adds at most its length in tokens. When the chat
template alone brings a calibration prompt near the cap, the sized probes
are `inconclusive` with reason `over_prompt_cap`.

A context under 512 tokens is too small for the calibration, and the sized
probes are `inconclusive` with reason `context_too_small`. So is
`context_fit` when the template leaves no room for a prompt of 85% of the
context.

The sized probes use the context `/api/ps` reports. When it reports none,
they assume `--num-ctx`, capped at the trained maximum since Ollama caps it
there, and the report's model notes say so.

## Outcomes and reasons

| Outcome | Meaning |
| --- | --- |
| `observed` | The claim's effect was seen |
| `not_observed` | The effect was not seen, and nothing in the response said so |
| `inconclusive` | The measurements did not decide; the reason says why |
| `unsupported` | The engine does not report what the probe needs |

| Probe | Reason | Outcome | When |
| --- | --- | --- | --- |
| `config_echo` | `matches_request` | observed | The loaded context equals `--num-ctx` |
| | `changed` | not_observed | It differs. When it equals the trained maximum, the remedy says to request that or less |
| | `not_requested` | inconclusive | No `--num-ctx`; the detail names the context the server chose and the trained maximum |
| | `no_effective_context` | unsupported | `/api/ps` has no `context_length` for the model |
| `prefix_cache` | `reused` | observed | Median warm/cold TTFT at or below `--max-warm-ratio` (default 0.5) |
| | `recomputed` | not_observed | Ratio at or above 0.8 with a cold TTFT of at least 50 ms |
| | `reported_reuse_without_speedup` | not_observed | As `recomputed`, while the server reports at least 80% of the warm prompt cached |
| | `speedup_without_reported_reuse` | inconclusive | Fast warm runs while the server reports at most 20% cached |
| | `prefill_too_short` | inconclusive | Ratio at or above 0.8 but the cold TTFT is under 50 ms, so overhead hides the prefill. A larger context gives a longer prompt |
| | `cold_already_cached` | inconclusive | The server reports half or more of a cold prompt cached |
| | `between_thresholds` | inconclusive | Ratio between `--max-warm-ratio` and 0.8 |
| `context_fit` | `evaluated_whole` | observed | At least 97% of the calibrated size was evaluated |
| | `cut_within_context` | not_observed | Under 90% was evaluated |
| | `refused_within_context` | not_observed | HTTP 400, 413 or 422 with an error naming the context length or size |
| `overflow` | `refused` | observed | HTTP 400, 413 or 422 with an error naming the context length or size |
| | `silently_truncated` | not_observed | Success with under 90% evaluated. The remedy names `truncate: false` and `num_ctx` |
| | `not_over_context` | inconclusive | Success with at least 97% evaluated: the context is larger than reported |

Between 90% and 97% evaluated, `context_fit` and `overflow` are
`inconclusive` with reason `near_threshold`. A request that failed in
another way is `inconclusive` with reason `request_failed`, or
`calibration_failed` during calibration. That includes a 401 from an auth
proxy, a 429, a 404, a 5xx and a timeout: none says anything about the
prompt's length, so none passes `overflow`. A `prefix_cache` run that
produced no output token is `inconclusive` with reason `no_first_token`. A
missing `prompt_eval_count` makes the sized probes `unsupported` with
reason `no_prompt_count`, and a server that reports no context and no
`--num-ctx` makes them `unsupported` with reason `no_context_length`.

## The report

`engine_audit.json` (`kind` `llmtracefx.engine_audit`, `schema_version` 1)
holds the engine version from `GET /api/version`, the model's digest and
its requested, loaded and trained context with the endpoint each came from,
the request settings and thresholds, the warm-up, the calibration and its
requests, each probe's claim, outcome, reason, detail, remedy and evidence,
and a count per outcome. Every request is kept with its prompt hash, record
count, predicted and evaluated prompt tokens, cached tokens, client TTFT,
server prompt-evaluation and load time, `done_reason` and whether the code
was recalled.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | No claim was contradicted |
| 1 | A flag value the audit rejects (such as `--pairs 0`), the warm-up request failed (the engine is down or the model is not pulled), or the report could not be written |
| 2 | At least one claim was `not_observed` |

The argument parser also exits 2, with a usage message, on a malformed
command line: an unknown flag or engine, a missing required flag, or a
value that is not a number. It does so before any request and before
`engine_audit.json` is written, so a CI job that must tell the two apart
can check that this run wrote the report, whose `exit_code` field repeats
the code.
