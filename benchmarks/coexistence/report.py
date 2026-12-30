"""Regenerate paired comparisons and a static, local Grafana dashboard."""
import argparse
import csv
import json
from math import ceil
from pathlib import Path
from statistics import median

from run import ARMS, DOMAINS, plan


def quantile(histogram, fraction):
    """Nearest-rank percentile of (integer microseconds, count) bins."""
    target = ceil(sum(n for _, n in histogram) * fraction)
    for us, n in histogram:
        target -= n
        if target <= 0:
            return us
    raise ValueError("No scans")


def rate_change(series):
    n = max(1, len(series) // 5)
    first, last = sum(series[:n]), sum(series[-n:])
    return 100 * (last / first - 1) if first else None


def summarize(trial, seconds):
    arm = trial["arm"]
    rows = trial["samples"]
    dt = sum(r["dt"] for r in rows)
    if not seconds * 0.8 <= dt <= seconds or rows[-1]["end"] > seconds:
        raise ValueError("Invalid sample coverage")
    powers = {d: sum(r[d] for r in rows) / dt for d in DOMAINS}
    result = dict(arm=arm, block=trial["round"], sampled_pct=100*dt/seconds,
                  combined_w=sum(powers.values()), **{d+"_w": p for d, p in powers.items()},
                  commands_s=sum(r["commands"] for r in rows) / dt,
                  peak_thermal=max(r["thermal"] for r in rows),
                  peak_used_gib=max(r["memory"] for r in rows) / 2**30)
    if arm not in ("idle", "llm"):
        scan = trial["scan"]
        counts = scan["docs"]
        hist = scan["latency_us"]
        if len(counts) != seconds or sum(counts) != sum(n for _, n in hist):
            raise ValueError("Incomplete scan counts")
        result.update(docs_s=sum(counts)/seconds, docs_drift_pct=rate_change(counts))
        for p in (50, 95, 99):
            result[f"p{p}_us"] = quantile(hist, p/100)
    if arm.startswith("llm"):
        llm = trial["llm"]
        counts = llm["tokens"]
        durations = llm["decode_127_us"]
        if len(counts) != seconds or not 0 <= sum(counts) - len(durations)*128 < 128:
            raise ValueError("Incomplete generation counts")
        result.update(tokens_s=sum(counts)/seconds, tokens_drift_pct=rate_change(counts),
                      ttft_ms=median(llm["ttft_us"])/1000,
                      decode_tokens_s=len(durations)*127e6/sum(durations))
    return result


def paired(rows):
    indexed = {(r["block"], r["arm"]): r for r in rows}
    for row in rows:
        if "docs_s" not in row:
            continue
        shared = "tokens_s" in row
        base = indexed[row["block"], "llm" if shared else "idle"]
        row["delta_mj_doc"] = 1000 * (row["combined_w"] - base["combined_w"]) / row["docs_s"]
        if shared:
            row["delta_tokens_pct"] = 100 * (row["tokens_s"]/base["tokens_s"] - 1)
            row["delta_ttft_pct"] = 100 * (row["ttft_ms"]/base["ttft_ms"] - 1)
    return rows


def load(folder):
    meta = json.loads((folder / "meta.json").read_text())
    trials = [json.loads(p.read_text()) for p in sorted(folder.glob("[0-9][0-9]-*.json"))]
    if [(t["round"], t["arm"]) for t in trials] != list(plan(meta["rounds"])):
        raise ValueError("Missing, duplicate or out-of-order trials")
    return meta, trials, paired([summarize(t, meta["seconds"]) for t in trials])


def dashboard(rows, pilot):
    source = {"type": "grafana-testdata-datasource", "uid": "ane-archive"}
    panels = []
    for i, (title, field, unit) in enumerate([
            ("MLX output including prefill", "tokens_s", "suffix: tok/s"),
            ("MLX median time to first token", "ttft_ms", "ms"),
            ("Veil scans", "docs_s", "suffix: docs/s"),
            ("Veil p99", "p99_us", "µs"),
            ("CPU + GPU + ANE + DRAM", "combined_w", "watt"),
            ("ANE commands", "commands_s", "ops"),
            ("ANE power", "ane_w", "watt"),
            ("MLX change from paired baseline", "delta_tokens_pct", "percent")]):
        blocks = sorted({r["block"] for r in rows})
        lines = ["Arm," + ",".join(f"Round {b}" for b in blocks)]
        for arm in ARMS:
            series = [r[field] for r in rows if r["arm"] == arm and field in r]
            if series:
                lines.append(arm + "," + ",".join(f"{v:.5f}" for v in series))
        panels.append(dict(id=i+1, title=title, type="barchart", datasource=source,
                           gridPos=dict(x=12*(i%2), y=10*(i//2), w=12, h=10),
                           options=dict(orientation="horizontal", showValue="always"),
                           targets=[dict(refId="A", datasource=source, scenarioId="csv_content",
                                         csvContent="\n".join(lines))],
                           fieldConfig=dict(defaults=dict(unit=unit, decimals=2), overrides=[])))
    label = "short pilot" if pilot else "sustained study"
    return dict(title=f"Veil + MLX · {label}", schemaVersion=39, panels=panels,
                refresh="", timepicker={"hidden": True}, editable=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    meta, _, rows = load(args.folder)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "trials.csv").open("w", newline="") as out:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
    chart = dashboard(rows, meta["pilot"])
    (args.output / "grafana.json").write_text(json.dumps(chart, indent=2) + "\n")
    fields = ["docs_s", "p50_us", "p95_us", "p99_us", "tokens_s", "delta_tokens_pct",
              "ttft_ms", "combined_w", "ane_w", "commands_s", "delta_mj_doc"]
    print("arm", *fields, sep=" | ")
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        print(arm, *(f"{median(r[k] for r in group):.3f}" if k in group[0] else "—"
                     for k in fields), sep=" | ")


if __name__ == "__main__":
    main()
