# Reproduce the Veil + MLX study

Use an Apple silicon Mac with macOS 15 or later. Follow the [Veil quickstart](../../README.md#run-locally) to install the project and verify the pretrained package. All commands below run from the Veil root with its Python 3.12 environment active. The study does not use a live prompt, editor integration, or the Gold evaluation data.

## Rebuild the tables without running models

Only Python 3.12's standard library is needed for this step.

```sh
python -m unittest discover -s benchmarks/coexistence -v
python benchmarks/coexistence/report.py benchmarks/coexistence/pilot .build/analysis
```

The command prints medians across trials and writes `trials.csv` and `grafana.json`. For the dashboard, use Grafana with its bundled TestData data source provisioned as [`ane-archive`](https://github.com/erayack/ane-exporter/blob/238adbaad3158ba5a8afe61cb99878b7441ce0e1/monitoring/provisioning/datasources/archive.yml). Import the generated JSON. Its CSV panels contain measured trial summaries, not simulated data. No live exporter or Prometheus server is required to view the results.

To preview the interactive Space and generate Hub-ready measurement tables without running the models, follow the [publication kit instructions](publication/README.md).

## Rebuild the PDF

The [two-page PDF](veil-pilot.pdf) is a fixed write-up of the archived pilot, not a template for new results. The [LaTeX source](veil-pilot.tex) includes vector charts and the plotted values from `pilot/trials.csv`. From the Veil root, run twice with pdfLaTeX (tested with BasicTeX 2025):

```sh
mkdir -p .build/latex-pilot
for pass in 1 2; do
  pdflatex -halt-on-error -output-directory=.build/latex-pilot benchmarks/coexistence/veil-pilot.tex
done
```

## Run on your Mac

Create a **separate** MLX environment to keep Core ML dependencies unchanged. Use a fresh sibling directory for the exporter. The exporter uses private IOReport APIs; the runner rejects unavailable counters.

```sh
git clone https://github.com/erayack/ane-exporter ../ane-exporter
git -C ../ane-exporter checkout 238adbaad3158ba5a8afe61cb99878b7441ce0e1
make -C ../ane-exporter
uv venv --python 3.12 .build/mlx
uv pip install --python .build/mlx/bin/python mlx==0.30.0 mlx-lm==0.28.4 transformers==4.57.3
MODEL=$(uvx --from huggingface-hub hf download mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3)
python benchmarks/coexistence/run.py --pilot --mlx-python .build/mlx/bin/python \
  --model "$MODEL" --out .build/pilot
python benchmarks/coexistence/report.py .build/pilot .build/pilot-summary
```

Use a new output directory each time. The pilot takes about five minutes. It allows battery operation at or above 40%. The full study requires **continuous AC power and over 15 hours**. Close other workloads and keep the lid open. After the pilot, run:

```sh
caffeinate -i python benchmarks/coexistence/run.py --mlx-python .build/mlx/bin/python \
  --model "$MODEL" --out .build/sustained
python benchmarks/coexistence/report.py .build/sustained .build/sustained-summary
```

Ctrl-C stops the study. The collector also stops on a power source change, serious or critical thermal pressure, worker failure, or inadequate counter coverage. Completed trial files remain local. Do not combine partial runs; the report rejects incomplete blocks. Review the outputs before sharing. No model output, wall-clock time, serial number, host name, or user paths are recorded in the trial files.

## Design

- **Ten conditions per round.** Idle and MLX alone are controls. Cross Veil device policy (CPU only or CPU + Neural Engine), scan rate (10/s or unthrottled), and MLX (absent or present). The paced load is illustrative, not a measured user distribution. Saturation means one synchronous scanner with no delay, not maximum hardware occupancy.
- **Order.** Shuffle with seed 1729, reverse in round two. The pilot uses two 10-second rounds per condition with a two-second pause between trials. The sustained protocol uses three 1,800-second rounds per condition with 60-second pauses and a new seeded shuffle in round three. Each trial starts fresh worker processes. Pauses are not guarantees of thermal equilibrium.
- **Veil.** Use the published [512-byte package](https://huggingface.co/erayack/veil/tree/747ee25f2677abfe0b88f2f5de2d0530a2cd8585) and the [same prediction and decoding code](../../veil/inference.py) for both compute policies. Warm up 30 scans. Repeat one synthetic 497-byte UTF-8 document from [worker.py](worker.py). Timing includes encoding, inference and span decoding. No long-document stitching is exercised. A CPU + Neural Engine policy excludes the GPU but does not guarantee every operator runs on the ANE.
- **MLX.** One GPU worker runs greedy Qwen2.5-0.5B-Instruct 4-bit generation. Each request starts with the same 128 pre-tokenized IDs, no reused KV cache, and 128 output steps regardless of EOS. Warm up two requests. TTFT starts at the generation call, not text tokenization. This tests a fixed compute workload, not chat quality.
- **Timing.** Workers wait for a common monotonic deadline after warmup. Throughput counts completed scans or generated tokens inside the measurement window, including tokens from the final partial request. Decode-only rate counts 127 inter-token intervals per completed request. Histograms store rounded microseconds; percentiles use nearest rank. Drift compares throughput in the final fifth of each trial with its first fifth.
- **Sampling.** Run ANE Exporter in one-shot mode with one-second intervals in every condition. Process startup and the final partial second leave gaps. Sum each domain’s joules and divide by the sum of measured window durations, not by nominal trial length. Require at least 80% coverage. Driver commands are not inference counts. Memory is system-wide used unified memory; thermal state is macOS pressure, not temperature.
- **Comparisons.** Compare MLX output tokens/s and TTFT with MLX alone in the same round. Compute incremental mJ/document as 1,000 × (combined watts − control watts) / scans per second. Use idle as the control for Veil alone and MLX alone for the concurrent cases. Combined watts sum CPU, GPU, ANE and DRAM estimates, not wall power or per-process energy. A negative difference is retained to show noise, not evidence of free computation. The unthrottled arms do unequal work.
- **Interpretation.** Individual scans are not independent trials. Report each round as well as the median. Compare background interference at equal throughput separately from maximum scan rate. Check drift, tail latency, power, and thermal pressure before extrapolating beyond these devices, models or workloads.
