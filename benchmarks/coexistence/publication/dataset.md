---
pretty_name: Veil and MLX on Apple silicon
language:
- en
license: apache-2.0
tags:
- apple-silicon
- apple-neural-engine
- coreml
- mlx
- inference
- benchmark
- energy
- latency
- secret-detection
configs:
- config_name: trials
  default: true
  data_files:
@TRIALS@
- config_name: samples
  data_files:
@SAMPLES@
---

# Veil and MLX on Apple silicon

Hardware measurements of [Veil](https://huggingface.co/erayack/veil) scanning locally while [Qwen2.5-0.5B-Instruct 4-bit](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit) generates on the GPU. These measurements are for performance analysis, **not training examples or detection accuracy scores**.

[Interactive viewer](https://huggingface.co/spaces/erayack/veil-ane-lab) · [Pilot PDF](https://huggingface.co/datasets/erayack/veil-ane-benchmarks/resolve/main/veil-pilot.pdf) · [LaTeX source](https://huggingface.co/datasets/erayack/veil-ane-benchmarks/blob/main/veil-pilot.tex) · [Protocol](https://github.com/erayack/veil/blob/main/benchmarks/coexistence/PROTOCOL.md) · [ANE Exporter](https://github.com/erayack/ane-exporter)

## Studies

@STUDIES@

The pilot uses a single synthetic 497-byte document. No live prompts, credentials, generated text, machine names or absolute timestamps are included. The fixed workload tests one model and one machine at a time. Do not pool different power modes or treat one-second samples as independent replications.

```python
from datasets import load_dataset

trials = load_dataset("erayack/veil-ane-benchmarks", "trials", split="pilot")
for row in trials:
    if row["arm"] == "llm-ane-paced":
        print(row["block"], row["tokens_s"], row["delta_tokens_pct"])
```

## Reading the tables

Join on `study`, `block` (round) and `arm`. Each block contains idle and MLX-only controls plus eight scanner conditions. The optional `llm-` prefix means concurrent generation. `cpu` means CPU only; `ane` permits CPU and Neural Engine. `paced` targets 10 scans/s and `saturated` repeats scans without a delay. A blank field means not applicable.

**trials** — one row per condition per round, in collection order.

- `docs_s`: completed scans/s. `p50_us`, `p95_us`, `p99_us`: nearest-rank scan latencies in microseconds.
- `tokens_s`: MLX output tokens/s including prefill. `decode_tokens_s`: completed requests only, excluding first tokens. `ttft_ms`: median time to first token without tokenization.
- `delta_tokens_pct`, `delta_ttft_pct`: percent change from MLX alone in that round. `docs_drift_pct`, `tokens_drift_pct`: last fifth vs first fifth.
- `cpu_w`, `gpu_w`, `ane_w`, `dram_w`, `combined_w`: domain and summed watts over observed intervals. `commands_s`: ANE driver commands/s, not inferences. `sampled_pct`: fraction of trial time sampled, in percent.
- `delta_mj_doc`: 1,000 × (combined watts − control watts) / scans per second. Control is idle or MLX alone in the same round. Negative estimates reflect noise, not negative energy use.
- `peak_used_gib`: peak system-wide used memory. `peak_thermal`: maximum macOS thermal state (0 nominal, 1 fair, 2 serious, 3 critical).

**samples** — one row per ANE Exporter window. `end_s` is the relative time when the collector received the result, `duration_s` is the measured window, and the four `*_j` fields are estimated joules during that window. `commands`, `thermal` and `memory_bytes` are the driver count, thermal state and used memory. Compute watts as total joules divided by summed sample duration. Sampling has gaps. Power is system-wide, not a process measurement or wall power.
