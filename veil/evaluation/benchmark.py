"""Convert the detector to FP16 Core ML and check all fixtures against PyTorch."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

import coremltools as ct
import numpy as np
import torch

from veil.data.corpus import evaluation
from veil.evaluation.metrics import report
from veil.network import decode, decode_edges, encode, load


def measure(model, inputs, exporter):
    for x in inputs[:30]:
        model.predict(x)
    timings, outputs = [], []
    for x in inputs:
        start = perf_counter_ns()
        out = model.predict(x)
        timings.append((perf_counter_ns() - start) / 1000)
        outputs.append(out['logits'][0])
    stats = dict(zip(['p50_us', 'p95_us'], np.percentile(timings, [50, 95]).tolist()))
    if exporter:
        # IOReport is system-wide. A separate sustained loop avoids mixing in load/warm-up.
        proc = subprocess.Popen([exporter, '--once', '--interval-ms', '1000'],
                                stdout=subprocess.PIPE, text=True)
        count = 0
        while proc.poll() is None:
            model.predict(inputs[count % len(inputs)])
            count += 1
        data, _ = proc.communicate()
        if proc.returncode:
            raise RuntimeError('exporter failed')
        stats['loop_calls'] = count
        for line in data.splitlines():
            if line.startswith(('apple_ane_commands_total ', 'apple_soc_power_watts{domain="ane"} ')):
                key, value = line.split()
                stats[key] = float(value)
    return np.stack(outputs), stats


@torch.no_grad()
def benchmark(exporter, width, context=False, structured=False):
    name = 'Veil' if structured else 'Context' if context else 'Micro'
    decoder = decode_edges if structured else decode
    filename = 'Veil' if structured and width == 512 else f'{name}{width}'
    package = Path(f'.build/{filename}.mlpackage')
    net = load(context=context, structured=structured)
    cases = evaluation()
    ids, _ = encode(cases, width)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    net.to(device)
    reference = torch.cat([net(x.to(device)).cpu() for x in ids.split(32)]).numpy()
    net.cpu()
    trace = torch.jit.trace(net, ids[:1])
    ml = ct.convert(trace, inputs=[ct.TensorType(name='ids', shape=ids[:1].shape, dtype=np.int32)],
                    outputs=[ct.TensorType(name='logits', dtype=np.float32)],
                    convert_to='mlprogram', minimum_deployment_target=ct.target.macOS15,
                    compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    ml.save(str(package))
    inputs = [{'ids': x.numpy()} for x in ids.split(1)]
    ref = [decoder(c, r) for c, r in zip(cases, reference)]
    for units in [ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_NE]:
        model = ct.models.MLModel(str(package), compute_units=units)
        scores, stats = measure(model, inputs, exporter)
        if not np.isfinite(scores).all():
            raise ValueError('nonfinite logits')
        predictions = [decoder(c, r) for c, r in zip(cases, scores)]
        results = report(cases, predictions)
        stats['span_disagreements'] = sum(a != b for a, b in zip(ref, predictions))
        stats['max_logit_error'] = float(abs(scores - reference).max())
        results['benchmark'] = stats
        prefix = '' if name == 'Micro' else name.lower() + '-'
        Path(f'.build/{prefix}{width}-{units.name}.json').write_text(json.dumps(results, indent=2))
        print(units.name, results['overall'], stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exporter', type=Path, help='optional ane-exporter binary for one-shot readings')
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--context', action='store_true')
    variant.add_argument('--structured', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    for width in [128, 512]:
        print('window', width)
        benchmark(args.exporter, width, args.context, args.structured)
