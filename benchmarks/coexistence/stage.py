"""Build review-only Hub folders from archived results. No network or inference."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil

from report import load
from run import DOMAINS, EXPORTER_REV, REVISION

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "publication"


def table(path, records):
    columns = list(dict.fromkeys(k for r in records for k in r))
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def study(path, name):
    meta, trials, rows = load(path)
    expected = (True, 2, 10, "battery") if name == "pilot" else (False, 3, 1800, "ac")
    if tuple(meta[k] for k in ("pilot", "rounds", "seconds", "power")) != expected:
        raise ValueError(f"Unexpected {name} protocol")
    if meta["revision"] != REVISION or meta["exporter"] != EXPORTER_REV:
        raise ValueError("Unexpected model or exporter revision")
    if (meta["chip"], meta["ram"], meta["os"]) != ("Apple M4 Pro", 24 * 2**30, "15.7"):
        raise ValueError("Review hardware description before using a different host")
    samples = []
    for trial, row in zip(trials, rows, strict=True):
        if "scan" in trial and trial["scan"]["bytes"] != 497:
            raise ValueError("Unexpected document length")
        for s in trial["samples"]:
            samples.append(dict(study=name, block=row["block"], arm=row["arm"],
                                end_s=s["end"], duration_s=s["dt"],
                                **{d + "_j": s[d] for d in DOMAINS},
                                commands=s["commands"], thermal=s["thermal"],
                                memory_bytes=s["memory"]))
    for record in rows + samples:
        for k, v in record.items():
            if k not in ("study", "arm") and v is not None and not math.isfinite(v):
                raise ValueError("Expected finite numeric measurements")
    return dict(seconds=meta["seconds"], rounds=meta["rounds"], power=meta["power"],
                rows=[dict(study=name, **r) for r in rows]), samples


def stage(out, sustained=None):
    inputs = {"pilot": HERE / "pilot"}
    if sustained:
        inputs["sustained"] = sustained
    prepared = {name: study(path, name) for name, path in inputs.items()}
    out.mkdir(parents=True, exist_ok=False)
    dataset, space, drafts = (out / n for n in ("dataset", "space", "drafts"))
    for folder in (dataset, space, drafts):
        folder.mkdir()
    for folder in (dataset, space):
        shutil.copyfile(HERE.parents[1] / "LICENSE", folder / "LICENSE")
    for doc in ("article.md", "model-card.md", "cover.png"):
        shutil.copyfile(SOURCE / doc, drafts / doc)
    for doc in ("veil-pilot.pdf", "veil-pilot.tex"):
        shutil.copyfile(HERE / doc, dataset / doc)

    card = (SOURCE / "dataset.md").read_text()
    descriptions = []
    studies = {}
    for name, (info, samples) in prepared.items():
        studies[name] = info
        rows = info["rows"]
        table(dataset / f"{name}-trials.csv", rows)
        table(dataset / f"{name}-samples.csv", samples)
        descriptions.append(f"- **{name}**: {len(rows)} trials, {len(samples):,} sample windows. "
                            f"{info['rounds']} rounds × {info['seconds']:,} s per condition, "
                            f"{info['power'].upper()} power.")
    for config in ("trials", "samples"):
        splits = "\n".join(f"  - split: {s}\n    path: {s}-{config}.csv" for s in inputs)
        card = card.replace(f"@{config.upper()}@", splits)
    (dataset / "README.md").write_text(card.replace("@STUDIES@", "\n".join(descriptions)))
    shutil.copyfile(SOURCE / "cover.png", space / "cover.png")
    (space / "README.md").write_text(
        (SOURCE / "space.md").read_text().rstrip() + "\n\n" + (SOURCE / "article.md").read_text()
    )
    html = (SOURCE / "index.html").read_text()
    payload = json.dumps(studies, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    (space / "index.html").write_text(html.replace("@STUDIES@", payload))
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for local review")
    parser.add_argument("--sustained", type=Path, help="Complete AC study, kept separate from pilot")
    args = parser.parse_args()
    stage(args.output, args.sustained)
