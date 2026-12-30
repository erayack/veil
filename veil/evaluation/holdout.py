"""Offline evaluation only. Keep the two renderings separate, never pool them."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from veil.evaluation.baselines import neural
from veil.data.context import read_aparte
from veil.evaluation.metrics import report
from veil.inference import WIDTH, engine, predict


def evaluate(name, gold=False, mask_only=False):
    edges = name == 'Veil'
    if mask_only and not edges:
        raise ValueError('--mask-only requires the structured detector')
    label = name + '-mask' if mask_only else name
    if name != 'lacuna':
        filename = 'Veil' if edges else f'{name}512'
        infer = engine(f'.build/{filename}.mlpackage')
    folder = 'gold' if gold else 'test'
    for suite in (['gold'] if gold else ['chat-fresh', 'chat-fresh-json']):
        cases = list(read_aparte(f'.build/{folder}/{suite}.jsonl'))
        if len(cases) != (775 if gold else 440):
            raise ValueError('Unexpected fixture size')
        if name == 'lacuna':
            predictions = neural(name, cases)
        else:
            def scan(case):
                return predict(case, infer, structured=edges, mask_only=mask_only)

            for c in cases[:30]:
                scan(c)
            predictions, times = [], []
            for c in cases:
                start = perf_counter_ns()
                predictions.append(scan(c))
                times.append((perf_counter_ns() - start) / 1000)
        result = report(cases, predictions)
        if name != 'lacuna':
            result['scan_us'] = dict(zip(['p50', 'p95'], np.percentile(times, [50, 95]).tolist()))
            print(label, 'warm document scan (µs)', result['scan_us'])
        result['multi_window'] = sum(len(c.text.encode()) > WIDTH for c in cases)
        Path(f'.build/{suite}-{label}.json').write_text(json.dumps(result, indent=2))
        print(suite, label, result['overall'], 'long documents:', result['multi_window'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name', choices=['Micro', 'Context', 'Veil', 'lacuna'])
    parser.add_argument('--gold', action='store_true')
    parser.add_argument('--mask-only', action='store_true')
    evaluate(**vars(parser.parse_args()))
