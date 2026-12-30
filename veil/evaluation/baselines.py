"""Offline adapters. Compare localized spans, not blocking or policy decisions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from veil.data.corpus import evaluation
from veil.evaluation.metrics import report

BUILD = Path('.build').resolve()


def aparte(cases):
    script = """
import {loadSecrets} from "@aparte/secrets";
import {readFileSync} from "node:fs";
const detector = await loadSecrets();
const spans = JSON.parse(readFileSync(0, "utf8")).map(text =>
  detector.detect(text).map(({start, end, text: match}) => {
    if (text.slice(start, end) !== match) throw Error("offset mismatch");
    return [Buffer.byteLength(text.slice(0, start)), Buffer.byteLength(text.slice(0, end))];
  }));
console.log(JSON.stringify(spans));
"""
    data = subprocess.check_output(['node', '--input-type=module', '-e', script],
                                   input=json.dumps([c.text for c in cases]), text=True, cwd=BUILD)
    return [[tuple(s) for s in spans] for spans in json.loads(data)]


def gitleaks(cases):
    predictions = [[] for _ in cases]
    with tempfile.TemporaryDirectory() as tmp:
        for i, c in enumerate(cases):
            Path(tmp, f'{i}.txt').write_text(c.text)
        data = subprocess.check_output([BUILD/'gitleaks', 'dir', '--no-banner', '--exit-code', '0',
                                        '-l', 'error', '-f', 'json', '-r', '-', '.'], cwd=tmp, env={})
        for row in json.loads(data):
            i = int(Path(row['File']).stem)
            raw = cases[i].text.encode()
            value = row['Secret'].encode()
            if not value or raw.count(value) != 1:
                raise ValueError('ambiguous finding')
            start = raw.index(value)
            predictions[i].append((start, start + len(value)))
    return predictions


def neural(name, cases):
    os.environ['HF_HUB_OFFLINE'] = '1'
    if name == 'cbx':
        import torch._dynamo  # initialize outside the upstream meta-device context
        torch.set_num_threads(4)
        sys.path.insert(0, str(BUILD/'cbx'))
        from cbx_secrets import SecretDetector
        det = SecretDetector(device='cpu')
        detect = det.extract
    else:
        os.environ['LACUNA_CACHE_DIR'] = str(BUILD/'cache')
        from lacuna.onnx_crf_engine import OnnxCRFEngine
        det = OnnxCRFEngine(model_dir=BUILD/'lacuna')

        def detect(text):
            return [dict(start=s.start, end=s.end, text=s.text) for s in det.scan(text).spans]
    result = []
    for case in cases:
        spans = []
        for s in detect(case.text):
            a, b = s['start'], s['end']
            if case.text[a:b] != s['text']:
                raise ValueError('offset mismatch')
            spans.append((len(case.text[:a].encode()), len(case.text[:b].encode())))
        result.append(spans)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name', choices=['aparte', 'gitleaks', 'lacuna', 'cbx'])
    name = parser.parse_args().name
    cases = evaluation()
    adapter = {'aparte': aparte, 'gitleaks': gitleaks}.get(name)
    scores = report(cases, adapter(cases) if adapter else neural(name, cases))
    (BUILD/f'{name}.json').write_text(json.dumps(scores, indent=2))
    print(name, scores['overall'])
