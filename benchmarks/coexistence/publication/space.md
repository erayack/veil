---
title: Veil ANE Lab
emoji: 🔬
colorFrom: purple
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Compare Veil scanning and MLX generation on Apple silicon
models:
- erayack/veil
- mlx-community/Qwen2.5-0.5B-Instruct-4bit
datasets:
- erayack/veil-ane-benchmarks
tags:
- apple-silicon
- apple-neural-engine
- coreml
- mlx
- secret-detection
- benchmark
- on-device
---

# Veil ANE Lab

Compare measured scanner latency, MLX throughput and system-wide power with and without concurrent inference. This is an offline viewer of archived measurements, not a live benchmark. No models are downloaded and no user text is collected.

[Method and code](https://github.com/erayack/veil/tree/main/benchmarks/coexistence) · [ANE Exporter](https://github.com/erayack/ane-exporter) · [Dataset](https://huggingface.co/datasets/erayack/veil-ane-benchmarks)
