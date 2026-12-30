"""Collect a paired Veil/MLX study locally. Launch from the Veil root."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import select
import subprocess as sp
import sys
import tempfile
from time import monotonic as clock, sleep

HERE = Path(__file__).resolve().parent
DOMAINS = ("cpu", "gpu", "ane", "dram")
REVISION = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
LLM = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
EXPORTER_REV = "238adbaad3158ba5a8afe61cb99878b7441ce0e1"
WEIGHTS = {
    "Veil.mlpackage/Manifest.json": "f157d21735b3d6adbfab1a30e3c0474ca55c4f79025165ae1f9c55d422cf70c8",
    "Veil.mlpackage/Data/com.apple.CoreML/model.mlmodel": "a0767538b482751dc1170e67f6cce101b6a5385a777a89ed2863375284692187",
    "Veil.mlpackage/Data/com.apple.CoreML/weights/weight.bin": "90e2f7b6e70126b42ddeedad8886bbc48a5d376317fe6dd912a1938e518d59d3",
}
ARMS = ["idle", "llm"] + [
    f"{prefix}{device}-{pace}" for prefix in ("", "llm-")
    for device in ("cpu", "ane") for pace in ("paced", "saturated")
]


def command(*cmd, timeout=10):
    return sp.check_output(cmd, timeout=timeout, text=True).strip()


def check_power(pilot):
    state = command("pmset", "-g", "batt")
    if "AC Power" in state:
        return "ac"
    percent = re.search(r"(\d+)%", state)
    if not pilot or not percent or int(percent[1]) < 40:
        raise RuntimeError("Connect AC power before continuing")
    return "battery"


def parse_sample(text):
    values = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            key, value = line.split()
            values[key] = float(value)
    for key in ("ane_exporter_sample_success", "apple_ane_commands_available",
                "apple_ane_energy_available"):
        if values[key] != 1:
            raise RuntimeError(f"Missing counter: {key}")
    if values["ane_exporter_invalid_deltas_total"] or values["ane_exporter_sample_errors_total"]:
        raise RuntimeError("Invalid IOReport sample")
    row = {d: values[f'apple_soc_energy_joules_total{{domain="{d}"}}'] for d in DOMAINS}
    row.update(dt=values["ane_exporter_window_seconds"], commands=values["apple_ane_commands_total"],
               thermal=values["apple_thermal_state"], memory=values["apple_memory_used_bytes"])
    if not all(math.isfinite(v) and v >= 0 for v in row.values()) or not 0.8 < row["dt"] < 1.5:
        raise RuntimeError("Invalid sample values")
    if row["thermal"] >= 2:
        raise RuntimeError("Thermal pressure serious or critical")
    return row


def plan(rounds):
    rng = random.Random(1729)
    for index in range(rounds):
        if index % 2 == 0:
            order = rng.sample(ARMS, len(ARMS))
        else:
            order.reverse()
        for arm in order:
            yield index + 1, arm


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except sp.TimeoutExpired:
            proc.kill()
            proc.wait()


def trial(args, arm, source, seconds):
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        workers = {}
        def launch(name, python, *inputs):
            dest = Path(tmp) / name
            proc = sp.Popen([python, HERE / "worker.py", name, dest, *inputs],
                            stdin=sp.PIPE, stdout=sp.PIPE, text=True,
                            env=dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"))
            stack.callback(stop, proc)
            workers[name] = proc, dest

        if arm.startswith("llm"):
            launch("llm", args.mlx_python, args.model)
        if arm not in ("idle", "llm"):
            launch("scan", sys.executable, *arm.removeprefix("llm-").split("-"))
        for proc, _ in workers.values():
            if not select.select([proc.stdout], [], [], 90)[0] or proc.stdout.readline().strip() != "ready":
                raise RuntimeError("Worker failed to warm up")

        at = clock() + 0.3
        for proc, _ in workers.values():
            print(json.dumps([at, seconds]), file=proc.stdin, flush=True)
        sleep(max(0, at - clock()))
        samples = []
        while clock() + 1.05 < at + seconds:
            if any(proc.poll() is not None for proc, _ in workers.values()):
                raise RuntimeError("Worker stopped during measurement")
            if len(samples) % 10 == 0 and check_power(args.pilot) != source:
                raise RuntimeError("Power source changed")
            row = parse_sample(command(args.exporter, "--once", "--interval-ms", "1000", timeout=5))
            elapsed = clock() - at
            if elapsed <= seconds:
                samples.append(dict(end=round(elapsed, 5), **row))
        sleep(max(0, at + seconds - clock()))
        data = {"arm": arm, "samples": samples}
        for name, (proc, dest) in workers.items():
            if proc.wait(timeout=20):
                raise RuntimeError(f"{name} failed")
            data[name] = json.loads(dest.read_text())
        if check_power(args.pilot) != source or sum(s["dt"] for s in samples) < seconds * 0.8:
            raise RuntimeError("Power changed or insufficient sample coverage")
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Two short rounds; allow battery above 40%%")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mlx-python", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--exporter", type=Path, default=Path("../ane-exporter/.build/ane-exporter"))
    args = parser.parse_args()
    seconds, rounds, rest = (10, 2, 2) if args.pilot else (1800, 3, 60)
    source = check_power(args.pilot)
    for name, digest in WEIGHTS.items():
        if sha256((Path(".build") / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Veil package mismatch: {name}")
    if (args.model.name != REVISION or
            sha256((args.model / "model.safetensors").read_bytes()).hexdigest() !=
            "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153"):
        raise RuntimeError("Use the pinned Qwen snapshot")
    if command("git", "-C", args.exporter.resolve().parents[1], "rev-parse", "HEAD") != EXPORTER_REV:
        raise RuntimeError("Use the pinned ANE Exporter checkout")
    parse_sample(command(args.exporter, "--once", "--interval-ms", "1000"))
    meta = dict(pilot=args.pilot, seconds=seconds, rounds=rounds, rest=rest, power=source,
                chip=command("sysctl", "-n", "machdep.cpu.brand_string"),
                ram=int(command("sysctl", "-n", "hw.memsize")), os=platform.mac_ver()[0],
                python=platform.python_version(), llm=LLM, revision=REVISION, exporter=EXPORTER_REV)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for i, (block, arm) in enumerate(plan(rounds), 1):
        if i > 1:
            sleep(rest)
        if check_power(args.pilot) != source:
            raise RuntimeError("Power source changed")
        print(f"{i}/{len(ARMS)*rounds}: {arm}", flush=True)
        data = trial(args, arm, source, seconds)
        data["round"] = block
        (args.out / f"{i:02}-{arm}.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
