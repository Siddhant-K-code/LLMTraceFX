# Instruments and GPU energy

These collectors record what the hardware reports during a run: Metal
tables from Apple Instruments, and GPU energy and power from the NVIDIA
and AMD drivers. The [prerequisites](measure.md#prerequisites-by-path)
list what each one needs.

## Apple Instruments and Metal

Check support before recording:

```bash
uv run llmtracefx-optimizer instruments capability

uv run llmtracefx-optimizer instruments plan \
  --output-trace output/metal.trace \
  --output-dir output/metal \
  --time-limit 30s \
  -- /path/to/local-command --its-argument
```

`plan` prints the exact `xctrace` invocation and runs no target command. The
recording path uses `record` in place of `plan`. Current parsing supports the
`metal-gpu-intervals` table and reports interval counts, duration sums, and
wall spans. It does not infer GPU utilization, occupancy, bandwidth, power, or
energy from those intervals.

A public, reproducible Apple Silicon example with a deterministic Metal
workload, sanitized measured evidence, integrity hashes, and charts lives in
[`examples/metal_evidence/`](https://github.com/Siddhant-K-code/LLMTraceFX/blob/main/examples/metal_evidence/README.md). Raw trace
bundles and XML exports are excluded by design.

## NVIDIA GPU energy (NVML)

Install the optional extra and check support:

```bash
uv sync --locked --extra nvml
uv run llmtracefx-optimizer gpu-energy capability

uv run llmtracefx-optimizer gpu-energy record \
  --output output/gpu-energy.json \
  -- python my_inference.py
```

`record` reads the NVML energy counter on each GPU before and after the
command and polls power every 100 ms while it runs. The evidence keeps two
energy figures apart:

- `energy` is the energy counter delta, labelled `measured_native`.
- `sampled_power_integral` is a trapezoid over the power samples, labelled
  `estimated`.

Power is read from `NVML_FI_DEV_POWER_INSTANT`, which carries the driver's
own timestamp, so the trapezoid uses driver time and repeated readings count
once. When the driver or binding cannot give a timestamped instant reading,
the GPU falls back to `nvmlDeviceGetPowerUsage` (a 1 s average on recent
GPUs) for the whole window, and `power_samples.instant_fallback_reason` says
why.

Both are device wide, so they include idle power and anything else on the
GPU. On every tick, `record` also asks NVML which processes use the selected
GPUs. A process that is not the command or one of its children makes the
window `contaminated`. Each tick also reads
`nvmlDeviceGetProcessUtilization` from the last sample seen, which reports
processes that used the GPU between two process lists. Those samples are
kept in `process_utilization`, and a PID seen only there is classified like a
listed one. When utilization cannot be read, the attribution reason says so.
When this cannot be checked, for example from inside a
container's PID namespace or with MIG enabled, the window is `unverifiable`.
Totals are only highlighted for an attributable window. To measure an
inference server that the command calls, pass its PID with `--gpu-pid`, for
example around `collect-api`. Exit codes: 0 attributable, 2 written but not
attributable, 1 on error or when the command fails, 3 when NVML is
unavailable.

To attach the energy to a record, save the evidence as
`gpu_energy_evidence.json` next to its `record.json`. `gate` and
`export otlp-metrics` read it from there, and `export otlp`, `perfetto` or
`perfetto-proto` take it with `--gpu-energy FILE`. The record file is never rewritten. Only an
attributable window that exited 0 and contains the whole run fills
`power.energy` (the counter delta) and `power.average_power`; anything else is
refused with a reason in `power.source.refused_reason`. The sampled power
integral is never used. Runs that share one window, or whose windows overlap
another run, are refused too.

To read a running [dcgm-exporter](https://github.com/NVIDIA/dcgm-exporter)
instead, pass `--source dcgm-exporter --dcgm-exporter-url
http://HOST:9400/metrics` to `capability` or `record`. No extra is needed.
`record` scrapes `/metrics` until the energy counter
(`DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION` in mJ, or
`DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL` in J from 4.9.0) changes before the
command, and again after it exits. The exporter adds no timestamps and
refreshes every `--collect-interval` (30 s by default), so the delta covers
more than the command. The evidence records the shortest and longest span the
delta can cover, and refuses `energy` with `bracket_too_wide` when the command
is less than `--min-run-share` (0.9) of the longest span. Run the exporter
with a short interval, for example `-c 1000`, and long commands. The exporter
does not report its interval, so `power_sampling.collect_interval` records the
value used and its `basis`: `--dcgm-collect-interval-ms`, the gap between
counter changes the scrapes saw, both when they agree, or the 30 s default.
Each bracket states `expected_max_overhead_ms` (one collect interval plus two
scrapes) and `min_command_ms_for_required_share`, and a refusal prints how
long the command would have to run. Power is
listed per scrape but not integrated, and the window is `unverifiable`
because the exporter has no process list. In a record, its evidence fills
only `power.energy`, and only with `--assume-isolated`.

## AMD GPU energy (amdsmi)

On Linux bare metal with ROCm, pass `--source amdsmi` to `capability` or
`record`. Install the `amdsmi` package that ships with ROCm, or the PyPI
release that matches your ROCm version:

```bash
uv pip install /opt/rocm/share/amd_smi
uv run llmtracefx-optimizer gpu-energy capability --source amdsmi

uv run llmtracefx-optimizer gpu-energy record --source amdsmi \
  --output output/gpu-energy.json \
  -- python my_inference.py
```

`record` reads `amdsmi_get_energy_count` on each GPU before the command,
every `--power-sample-interval-ms` while it runs, and after it exits.
`energy` is the sum of the accumulator deltas times the
`counter_resolution` the library reports, labelled `measured_native`, and
`average_power` divides it by the span of the driver timestamps. Every read
is kept in `energy_counter`. ROCm SMI reports 15.3 uJ per count while the
kernel documents 2^-16 J, so the energy can read about 0.27% high.

Some GPUs keep a 32 bit counter. A step that goes backwards counts as one
wrap only when the power it implies stays under twice the power cap (3000 W
when the cap is unknown); otherwise `energy` is refused as `counter_reset`.
An interval long enough to hide a whole wrap is refused as
`step_could_hide_wrap`. There are no power samples, so
`sampled_power_integral` is always `null`.

Each tick also reads `amdsmi_get_gpu_process_list`, and a process that is
not the command or one of its children makes the window `contaminated`.
amdsmi has no per process samples between lists, so a short process that
starts and exits between two ticks is not seen, and the attribution reason
says so. With compute partitioning (anything but SPX) the window is
`unverifiable`. The evidence fills a record the same way as NVML evidence.
Exit codes match NVML, with 3 when amdsmi is unavailable.
