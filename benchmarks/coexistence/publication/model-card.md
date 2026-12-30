### Running alongside a local LLM

In a [short pilot on an M4 Pro](https://github.com/erayack/veil/tree/main/benchmarks/coexistence), Veil scanned 1,633 documents/s with CPU + Neural Engine versus 1,238 on CPU alone while MLX ran Qwen2.5-0.5B-Instruct (4-bit). With unthrottled CPU + Neural Engine scanning, MLX generated 0.7–1.2% fewer tokens/s than when running alone. At 10 scans/s, the direction of the difference changed between rounds.

These were two 10-second trials per condition on battery with one repeated 497-byte document. They do not establish sustained performance or energy savings.

[Interactive results](https://huggingface.co/spaces/erayack/veil-ane-lab) · [Measurements](https://huggingface.co/datasets/erayack/veil-ane-benchmarks) · [Pilot PDF](https://github.com/erayack/veil/blob/main/benchmarks/coexistence/veil-pilot.pdf)
