# Veil

[Model weights](https://huggingface.co/erayack/veil) · [Model card](MODEL_CARD.md) · [Evaluation](#evaluation) · [Apache 2.0](LICENSE)

**On-device secret detection for Apple silicon.** Veil finds likely passwords, API keys, and tokens in text and returns their UTF-8 byte ranges. Inference runs locally through Core ML. It doesn’t send text to a service or modify the input.

```python
from veil import load_scanner

scan = load_scanner()  # Load once, then reuse across documents.
scan('🔑 DB_PASSWORD="Cedar42!River"')  # [(18, 31)]
```

The example uses a fictional password. The range starts after the opening quote and stops before the closing quote. The emoji occupies four bytes, so these offsets apply to `text.encode("utf-8")`, not to a Python string slice.

> **For review only.** Use matches to guide review. Veil can miss credentials, mark only part of a value, or flag a harmless identifier. An empty result does not mean a document is safe to share.

## Run locally

You’ll need an Apple silicon Mac running **macOS 15 or later**, the Xcode Command Line Tools, and [uv](https://docs.astral.sh/uv/). To run the pretrained model:

```sh
git clone https://github.com/erayack/veil.git
cd veil
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
uvx --from huggingface-hub hf download erayack/veil --local-dir .build
(cd .build && shasum -a 256 -c SHA256SUMS)
python -m examples.scan
```

The [example](examples/scan.py) runs offline and prints only offsets. The download includes `Veil.mlpackage` for Core ML and `veil.pt` for PyTorch. No training data is needed for inference.

To **train from scratch** instead, run `make model` in a fresh checkout after installing dependencies, skipping the pretrained download. This fetches training data, trains the detector, and exports Core ML packages. A fresh training run can produce different predictions.

<details>
<summary>Why does Core ML Tools warn about PyTorch?</summary>

The pinned environment uses PyTorch 2.7.1. Core ML Tools lists 2.7.0 as its latest tested release. The example and the reported benchmarks ran with the pinned environment. The warning is separate from the scanner’s output.

</details>

## How it works

Veil reads bytes directly, without a tokenizer. A small convolutional network scores each byte for three things: whether it belongs to a secret, whether it starts one, and whether it ends one. For long documents, Veil joins scores from overlapping 512-byte windows **before** choosing spans. A credential can cross a window boundary without being split into separate findings.

The model has **1.18 million parameters** and about **2.36 MB of FP16 weights**. On an M4 Pro, a warm scan of a complete Gold document took **0.46 ms median** and **0.90 ms p95**, including encoding and decoding.

### Running alongside a local LLM

In a short M4 Pro pilot with MLX generating on the GPU, enabling the Neural Engine increased Veil’s unthrottled scan rate from **1,238 to 1,633 scans/s**. MLX generated 0.7–1.2% fewer tokens/s than it did alone. At 10 scans/s the difference changed sign between rounds. Two 10-second trials per condition on battery cannot establish sustained performance or energy savings.

[Read the study](benchmarks/coexistence/publication/article.md) · [Interactive dashboard](https://huggingface.co/spaces/erayack/veil-ane-lab) · [PDF](benchmarks/coexistence/veil-pilot.pdf) · [Dataset](https://huggingface.co/datasets/erayack/veil-ane-benchmarks)

## Evaluation

| Suite | Documents | Exact span F1 | Secrets fully covered | Clean documents flagged |
|---|---:|---:|---:|---:|
| Aparte Secrets Gold | 775 | 87.7% | 730 / 756 | 72 / 242 |
| English and French chat | 440 | 81.5% | 366 / 396 | 16 / 110 |
| Same chat serialized as JSON | 440 | 63.7% | 356 / 396 | 19 / 110 |

**Exact F1** requires both boundaries to match. **Full coverage** allows extra surrounding bytes but never counts a partial match. On Gold, Veil located 716 secrets exactly, covered 14 with extra bytes, marked 8 partially, and missed 18 entirely.

Formatting matters. On the same 440 messages, the number of fully covered values with extra bytes rose from 38 in plain text to 100 in JSON. These are two views of the same messages, not separate samples.

```sh
make evaluate              # Download the evaluation splits and run the detector
python -m unittest -v      # Some checks require the datasets or an Apple GPU
make placement             # Inspect Core ML’s preferred compute devices
```

See the [model card](MODEL_CARD.md) for training details, dataset attribution, benchmark comparisons, and limitations.

## Repository layout

| Directory | Contents |
|---|---|
| [`veil/`](veil/) | Scanner, network, training, [data preparation](veil/data/) and [evaluation](veil/evaluation/) |
| [`examples/`](examples/) | Runnable examples with fictional credentials |
| [`scripts/`](scripts/) | Dataset downloads, optional baselines and Core ML placement checks |
| [`benchmarks/coexistence/`](benchmarks/coexistence/) | Concurrent Veil and MLX pilot, protocol, measurements and reporting tools |
| [`tests/`](tests/) | Regression tests for detection, training and evaluation |

Local builds and downloaded datasets stay in `.build/`. The pilot measurements and report are archived in `benchmarks/coexistence/`.

## License

Veil’s source code and pretrained weights (`Veil.mlpackage` and `veil.pt`) are licensed under the [Apache License, Version 2.0](LICENSE). The [training and evaluation datasets](MODEL_CARD.md#training-data-and-attribution) retain their own licenses.
