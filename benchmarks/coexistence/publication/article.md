# Can the Neural Engine scan for secrets while my GPU runs a local LLM?

![Veil and ANE Exporter: concurrent inference pilot on Apple M4 Pro](cover.png)

I wanted to catch an API key in a prompt before I hit send. My local LLM was already using the GPU. Could I run a second model often enough to check text as I typed, without slowing down generation?

I built [Veil](https://huggingface.co/erayack/veil), a secret detector with 2.36 MB of FP16 weights, and trained it from scratch. It reads UTF-8 bytes directly, so it doesn't need a tokenizer. Core ML can run it on the CPU and Apple Neural Engine, keeping the GPU out of the scanner's compute policy.

That answers where the scanner can run. It doesn't tell me what happens to the LLM. Both models still share memory bandwidth and a power budget.

## The difference between checking a prompt and running a benchmark

I tested two scenarios on an M4 Pro. In one, Veil scanned the same synthetic 497-byte document ten times a second. In the other, it started the next scan as soon as the previous one finished.

The difference surprised me. While MLX was generating text, the median CPU + Neural Engine scan took **0.600 ms in the tight loop** but **1.003 ms at ten scans per second**. If I'd reported only the tight loop, I'd have understated the latency of the background check I actually wanted.

This is a pilot: two ten-second measurements per condition, on battery. The scanner ran against a fixed input, not a live editor or anyone's messages.

## What the LLM saw

I used [Qwen2.5-0.5B-Instruct, quantized to 4 bits](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit). MLX generated 128 tokens at a time from the same 128 input tokens with a fresh cache. I counted output tokens over the full measurement window, including prefill.

The LLM by itself generated 371.2 tokens/s in the first round and 367.9 in the second. I reversed the order of the tests in round two. Each percentage below is relative to the LLM running alone **in that round**.

| Concurrent scanner | Round 1 | Round 2 |
|---|---:|---:|
| CPU, 10 scans/s | −0.59% | −0.43% |
| CPU + Neural Engine, 10 scans/s | +1.70% | −0.14% |
| CPU, unthrottled | +0.13% | +0.65% |
| CPU + Neural Engine, unthrottled | −1.19% | −0.71% |

At ten scans a second, the change with the Neural Engine switched signs. The two solo baselines differed by about 0.9% on their own. I can't separate a small effect on generation from normal variation in this pilot.

The clearer result was on the scanner side. With MLX running, Veil went from **1,238 to 1,633 scans/s** when I enabled the Neural Engine in the tight loop. That's 32% more scans. It also means the two configurations weren't doing equal amounts of work.

## Why I wouldn't claim a battery saving

I used [ANE Exporter](https://github.com/erayack/ane-exporter) to collect system-wide driver activity and power estimates. It showed about 30 ANE commands per second when Veil scanned ten times per second alongside MLX. At full speed, it showed about 1,642 commands per second. A driver command isn't an inference.

To estimate the extra energy per scan, I subtracted the MLX-only power from the combined CPU, GPU, ANE and DRAM estimate, then divided by scans per second. For paced CPU + Neural Engine scanning, I got **−158 mJ** in one round and **+33 mJ** in the other. The negative estimate shows how easily background variation can overwhelm the signal.

I'd use this pilot to choose what to measure next, not to promise that an always-on scanner is free. Longer trials can tell us whether throughput drifts as the machine heats up. A larger LLM is a separate test.

[Explore the measurements](https://huggingface.co/spaces/erayack/veil-ane-lab) · [Download the data](https://huggingface.co/datasets/erayack/veil-ane-benchmarks) · [Read the pilot PDF](https://github.com/erayack/veil/blob/main/benchmarks/coexistence/veil-pilot.pdf) · [Reproduce the study](https://github.com/erayack/veil/blob/main/benchmarks/coexistence/PROTOCOL.md)
