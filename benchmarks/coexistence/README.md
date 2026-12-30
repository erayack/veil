# Can Veil scan alongside a local LLM without slowing it down?

**Short pilot, not a sustained result.** On an M4 Pro running a small MLX model, enabling the Neural Engine let Veil scan **32% more documents per second** than CPU alone in a tight loop. MLX generated **0.7–1.2% fewer tokens per second** than when it ran alone. At 10 scans per second, the direction of the MLX difference changed between rounds.

These are two 10-second observations per condition on battery. They do not establish zero interference, an energy saving, or thermal stability. The GPU is excluded from Veil’s Core ML compute policy, but the two workloads still share resources such as power and memory bandwidth.

[Article](publication/article.md) · [Interactive dashboard](https://huggingface.co/spaces/erayack/veil-ane-lab) · [Dataset](https://huggingface.co/datasets/erayack/veil-ane-benchmarks) · [PDF report](veil-pilot.pdf) · [LaTeX source](veil-pilot.tex) · [Protocol and reproduction](PROTOCOL.md) · [Trial data](pilot/) · [Summary CSV](pilot/trials.csv) · [Grafana dashboard](pilot/grafana.json)

## What happened to the LLM?

The same Mac ran Qwen2.5-0.5B-Instruct 4-bit on the GPU throughout each MLX trial. The model generated 128 tokens per request from a fixed 128-token input. Rates include prefill. Each percentage compares one trial to MLX alone **in that round**. The second round reversed the order of the first.

| Veil workload during generation | MLX tokens/s, round 1 | MLX tokens/s, round 2 | Change, round 1 | Change, round 2 | Median TTFT |
|---|---:|---:|---:|---:|---:|
| Off | 371.2 | 367.9 | — | — | 27.11 ms |
| CPU, 10 scans/s | 369.0 | 366.3 | −0.59% | −0.43% | 27.15 ms |
| CPU + ANE, 10 scans/s | 377.5 | 367.4 | +1.70% | −0.14% | 26.83 ms |
| CPU, unthrottled | 371.7 | 370.3 | +0.13% | +0.65% | 27.67 ms |
| CPU + ANE, unthrottled | 366.8 | 365.3 | −1.19% | −0.71% | 27.49 ms |

TTFT is time to the first generated token, excluding tokenization. The two MLX-only rates differed by about 0.9%. That variation is comparable to several of the measured differences. Two rounds are too few to distinguish a small slowdown from ordinary run-to-run variation.

## What happened to Veil?

The scanner repeatedly processed a 497-byte synthetic configuration and log snippet, including UTF-8 encoding, model prediction and span decoding. Values below are medians of the two trial statistics, not percentiles pooled across trials.

| Concurrent scan policy | Scans/s | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| CPU, paced | 10 | 1.172 ms | 1.336 ms | 2.154 ms |
| CPU + ANE, paced | 10 | 1.003 ms | 1.097 ms | 1.412 ms |
| CPU, unthrottled | 1,238 | 0.794 ms | 0.880 ms | 1.009 ms |
| CPU + ANE, unthrottled | 1,633 | 0.600 ms | 0.681 ms | 0.839 ms |

The throughput advantage appeared in both rounds (+31.3% and +32.5%). Without MLX, the corresponding unthrottled rates were 1,294 and 1,688 scans/s. The paced trials show why a tight loop alone is a poor proxy for intermittent background work: even with MLX active, the median CPU + ANE scan took 1.003 ms when paced versus 0.600 ms in a tight loop.

## What did ANE Exporter see?

[ANE Exporter](https://github.com/erayack/ane-exporter) observed no ANE commands during the MLX-only or CPU-only controls. With MLX and unthrottled CPU + ANE scanning, it measured about **1,642 driver commands/s** and **1.59 W** of estimated ANE power. At 10 scans/s it measured about 30 commands/s. A command is not an inference.

The combined CPU, GPU, ANE and DRAM estimate was 21.03 W for MLX alone, 25.08 W with unthrottled CPU scanning, and 26.12 W with unthrottled CPU + ANE scanning. These are system-wide estimates at **different scan rates**, not wall power or a controlled comparison of energy efficiency.

At 10 CPU + ANE scans/s alongside MLX, subtracting the MLX-only baseline produced −158 and +33 mJ per document across the two rounds. That sign change makes a per-document energy claim unreliable. All 160 sample windows reported nominal thermal pressure. Peak system-wide memory use was 20.1 GiB of 24 GiB. One-shot sampling covered at least 80.4% of each trial.

## What remains open

The pilot ran on macOS 15.7 on battery, with other ordinary desktop activity possible. It used a single small LLM, one repeated document, and short observation windows. It cannot predict the impact on a larger memory-bound model or on battery life. The [AC-powered protocol](PROTOCOL.md) repeats all ten conditions for 30 minutes each across three rounds to test drift and thermal behavior.
