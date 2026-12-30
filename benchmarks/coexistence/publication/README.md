# Publication kit

The source files here are **drafts and templates**, not upload directories. Build a fresh review folder from the Veil root. This uses only Python's standard library, reads archived measurements, and never starts a model, exporter or server.

```sh
python -m unittest discover -s benchmarks/coexistence -v
python benchmarks/coexistence/stage.py .build/veil-hub
(cd .build/veil-hub && shasum -a 256 -c SHA256SUMS)
open .build/veil-hub/space/index.html
```

The interactive preview is a self-contained static HTML file. It works offline. The trial download includes all rounds and conditions for the selected study, not just the displayed filters.

## After the AC study

Follow the [collection protocol](../PROTOCOL.md). Once all 30 trials are present, stage a **new** bundle:

```sh
python benchmarks/coexistence/stage.py .build/veil-hub-ac --sustained .build/sustained
```

This adds a separate sustained split to each dataset configuration and a study selector to the Space. It does not merge battery and AC measurements. The article, cover, model-card excerpt and PDF remain explicitly about the pilot; write and review the sustained conclusions separately.

## Review before publishing

1. Review the source revision and [pilot PDF](../veil-pilot.pdf). Confirm the local pilot files and protocol are on GitHub before using the draft links.
2. Review the generated CSVs and metadata, file checksums, license and proposed repository names. Only the numeric trial and sample tables are exported, not raw benchmark directories, prompts, model outputs or logs.
3. Proposed dataset: `erayack/veil-ane-benchmarks`. Use only the staged `dataset/` directory. Verify the Hub viewer for both configurations. The dataset includes the PDF and LaTeX source.
4. Proposed static Space: `erayack/veil-ane-lab`. Use only the staged `space/` directory. Check mobile layout, round selection and CSV download. Confirm the Space links to the two models and the dataset.
5. Append `drafts/model-card.md` to the existing Veil performance section. Do not list performance data as a training dataset or replace the model card's existing metadata.
6. Check all links, then use `drafts/article.md` and the 1200 × 630 `drafts/cover.png` in the [Hugging Face article editor](https://huggingface.co/new-blog). Editable artwork is in [cover.svg](cover.svg).
7. Verify the public pages as a signed-out reader. No publication or authentication is performed by the staging script.
