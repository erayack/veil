"""Isolated CPU/Core ML or MLX worker. No prompts or predictions in the output."""
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import monotonic as clock, sleep


def start():
    print("ready", flush=True)
    at, seconds = json.loads(input())
    sleep(max(0, at - clock()))
    return at, seconds


def scan(engine, pace):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import coremltools as ct
    from veil.data.corpus import Case
    from veil.inference import predict

    units = ct.ComputeUnit.CPU_ONLY if engine == "cpu" else ct.ComputeUnit.CPU_AND_NE
    model = ct.models.MLModel(".build/Veil.mlpackage", compute_units=units)

    def infer(x):
        return model.predict({"ids": x})["logits"][0]

    # A fixed, single-window document. Include UTF-8 encoding and decoding.
    text = '🔑 DB_PASSWORD="Cedar42!River"\n' + "INFO staging: build complete\n" * 16
    assert len(text.encode()) <= 512

    def once():
        return predict(Case("", text, ()), infer, structured=True)

    for _ in range(30):
        once()
    at, seconds = start()
    hist = Counter()
    counts = [0] * seconds
    n = 0
    while True:
        if pace == "paced":
            delay = at + n / 10 - clock()
            if delay > 0:
                sleep(delay)
        before = clock()
        if before >= at + seconds:
            break
        once()
        done = clock()
        if done >= at + seconds:
            break
        hist[round((done - before) * 1e6)] += 1
        counts[int(done - at)] += 1
        n += 1
    return dict(bytes=len(text.encode()), docs=counts, latency_us=sorted(hist.items()),
                versions={k: version(k) for k in ("coremltools", "torch", "numpy")})


def llm(path):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step

    if mx.default_device() != mx.gpu:
        raise RuntimeError("GPU required for MLX")
    model, _ = load(path)
    prompt = mx.array(list(range(100, 228)))

    def request():
        # Fixed number of greedy steps, fresh KV cache, no text processing or EOS stop.
        return generate_step(prompt, model, max_tokens=128)

    for _ in range(2):
        if sum(1 for _ in request()) != 128:
            raise RuntimeError("Unexpected generation length")
    mx.synchronize()
    at, seconds = start()
    counts = [0] * seconds
    ttft, decode = [], []
    while clock() < at + seconds:
        before = clock()
        for i, _ in enumerate(request()):
            done = clock()
            if done >= at + seconds:
                break
            counts[int(done - at)] += 1
            if i == 0:
                first = done
                ttft.append(round((first - before) * 1e6))
            elif i == 127:
                decode.append(round((done - first) * 1e6))
    return dict(tokens=counts, ttft_us=ttft, decode_127_us=decode,
                versions={k: version(k) for k in ("mlx", "mlx-lm", "transformers")})


if __name__ == "__main__":
    kind, output, *args = sys.argv[1:]
    data = llm(*args) if kind == "llm" else scan(*args)
    Path(output).write_text(json.dumps(data, separators=(",", ":")))
