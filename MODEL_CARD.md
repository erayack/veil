# Veil model card

[Pretrained weights](https://huggingface.co/erayack/veil) · [Run the example](README.md#run-locally) · [Training data](#training-data-and-attribution) · [Evaluation](#evaluation) · [Performance](#performance)

## License

Veil’s source code and pretrained weights (`Veil.mlpackage` and `veil.pt`) are licensed under the [Apache License, Version 2.0](LICENSE). The [training and evaluation datasets](#training-data-and-attribution) retain their own licenses.

## Intended use

Veil locates likely credential values in UTF-8 text for local review. It can help a developer highlight suspicious spans in a configuration snippet, a log, or a message. It does not identify the provider, verify that a credential works, or decide whether a document can be shared.

**Do not rely on Veil alone for automatic redaction or leak prevention.** A partial finding can leave part of a credential exposed. False positives can also remove useful identifiers. Review the original context locally and avoid logging matched values.

## Input and output

The [Python example](examples/scan.py) accepts a string and returns ordered, non-overlapping `(start, end)` pairs. Positions are zero-based UTF-8 **byte** offsets with an exclusive end. Each boundary falls between complete Unicode code points. For JSON, the offsets refer to the serialized input, including escape bytes.

The Core ML package produces scores, not final spans. To use it outside the example, follow the [windowing](veil/inference.py) and [decoding](veil/network.py) implementations:

| Interface | Representation |
|---|---|
| `ids` | `int32[1, 512]`. Add one to each input byte; reserve zero for right padding. |
| `logits` | `float32[1, 3, 512]`. Channels score membership, first byte, and last byte, in that order. |
| Long documents | Advance by 320 bytes. At each overlap, discard 96 bytes from each adjacent window’s interior-facing edge. Ignore padding. |
| Span selection | Decode once across the document. Dynamic programming chooses non-overlapping intervals using the start and end scores plus mask evidence. |

For each code point, the decoder takes the maximum mask logit across its bytes, clips it to ±4, and multiplies it by 0.35. It charges 1.5 for each boundary. These are scoring rules, not calibrated probabilities.

## Training data and attribution

Veil was trained from scratch on generated credentials in prose, configuration files, HTTP examples, and developer output. Local generators include English, French, German, Spanish, and Turkish messages, plus escaped and nested JSON. Training also uses the `templates`, `configs`, `http`, and `negatives` splits of Aparte Secrets Data.

| Resource | Role |
|---|---|
| [Aparte Secrets Data](https://huggingface.co/datasets/apartejs/aparte-secrets-data/tree/e787b53d325dc0c3f475bc800f4397e3f3459168) by apartejs | Training examples |
| [Aparte Secrets Gold](https://huggingface.co/datasets/apartejs/aparte-secrets-gold/tree/efca9c0004ac8435ef58c0dcaec61c88605fbb76) by apartejs | Gold and chat evaluation splits |
| [WildChat](https://huggingface.co/datasets/allenai/WildChat) | Conversation context for Aparte’s synthetic credential evaluation |

Both Aparte datasets are distributed under [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/). This attribution applies to the datasets. The [download script](scripts/fetch-data.sh) pins their revisions and keeps downloaded rows under `.build/`. The credentials are synthetic; the surrounding conversations need not be. Treat the source text accordingly.

### Training recipe

- **Network:** 1,182,723 parameters. A 128-dimensional byte embedding feeds ten residual convolutional blocks with a 133-byte receptive field. A final projection produces the three scores.
- **Optimization:** 4,400 batches of 48 windows, each up to 192 bytes. AdamW with a one-cycle schedule, peak learning rate 0.001, gradient norm capped at 1, seed 2904. Positive loss weights are 2 for membership and 12 for each boundary.
- **Export:** PyTorch to FP16 Core ML, targeting macOS 15. The [benchmark](veil/evaluation/benchmark.py) exports 128- and 512-byte models. Document evaluation and the example use the 512-byte model with CPU and Neural Engine enabled.

The [pretrained release](https://huggingface.co/erayack/veil/tree/main) includes the 512-byte `Veil.mlpackage`, the PyTorch state dictionary `veil.pt`, and `SHA256SUMS` for both artifacts.

Run `make model` in a fresh checkout to train and export. Use `make evaluate` for full-document results. The build keeps weights, packages, and JSON reports under `.build/`. Existing artifacts are reused; use a separate checkout for a clean rebuild. The seed does not guarantee bit-identical training across systems.

## Evaluation

The detector and decoder were frozen before downloading the 775-document Gold split. Aparte used Gold during development, and Veil trains on other data from the same source. No exact training-document matches were found in the evaluation splits. This check does not exclude shared templates or near-duplicates. The chat suites were previously used for evaluation.

### Gold by document type

| Subset | Documents | Exact F1 | Fully covered | Partial | Missed | Clean flagged |
|---|---:|---:|---:|---:|---:|---:|
| English | 225 | 88.1% | 186 / 190 | 2 | 2 | 22 / 75 |
| Code | 325 | 88.0% | 360 / 376 | 4 | 12 | 25 / 92 |
| French | 225 | 86.7% | 184 / 190 | 2 | 4 | 25 / 75 |
| **Overall** | **775** | **87.7%** | **730 / 756** | **8** | **18** | **72 / 242** |

[Scoring](veil/evaluation/metrics.py) compares sets of byte intervals, not secret categories. Full coverage requires a single predicted interval to contain the entire labeled value. A clean document counts as flagged if it has at least one prediction. Gold therefore had **96.6% full-value coverage** and **70.2% clean-document specificity**. The latter is the share of clean documents with no findings.

### Decoder and baseline comparison

| Detector | Gold exact F1 | Gold fully covered | Gold clean flagged | Chat exact F1 | JSON exact F1 |
|---|---:|---:|---:|---:|---:|
| Veil | 87.7% | 730 / 756 | 72 / 242 | 81.5% | 63.7% |
| Same weights, mask only | 72.9% | 718 / 756 | 109 / 242 | 64.7% | 51.3% |
| Lacuna v16 INT8 | 81.3% | 657 / 756 | 38 / 242 | 78.8% | 57.6% |

The mask-only comparison isolates the decoder. Using boundary scores reduced partial detections from 29 to 8 but increased complete misses from 9 to 18. Lacuna flagged fewer clean Gold documents and fully covered more chat values in both plain text (374 versus 366) and JSON (367 versus 356). Higher exact F1 does not imply better protection on every input.

Chat and JSON are the same 440 English and French messages rendered two ways. The results are reported separately. Training-language coverage is not evidence of accuracy in those languages: these suites do not independently evaluate Turkish, German, or Spanish.

## Performance

Measurements from one warm run on an Apple M4 Pro, macOS 15.7. Model loading and compilation are excluded.

| Operation | Median | p95 |
|---|---:|---:|
| One 512-byte prediction, CPU only | 475 µs | 503 µs |
| One 512-byte prediction, CPU + Neural Engine | 288 µs | 310 µs |
| Complete Gold document, CPU + Neural Engine | 458 µs | 899 µs |

Single-window timings use 600 batch-one calls after 30 warmups and exclude encoding and decoding. The document measurement includes Python encoding, inference, stitching, and decoding after 30 warmups. Of the 775 documents, 56 required multiple windows.

`make placement` reports Core ML’s preferred devices, not a trace of executed operations. The measured 512-byte model had 38 operations assigned a Neural Engine preference and 8 a CPU preference. A separate one-second load test recorded 3,514 system-wide Neural Engine commands versus zero for CPU only. Those counts are not per-document measurements. Performance varies with hardware, system load, and input length.
