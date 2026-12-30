import copy
import json
from pathlib import Path
import random
import unittest

import numpy as np
import torch

from veil.data.boundary import boundary_stream, serialize
from veil.data.context import WINDOW, read_aparte
from veil.data.corpus import Case, evaluation
from veil.inference import predict
from veil.network import Micro, encode, decode_edges
from veil.train import CONTEXT_BATCH, SEED, STRUCTURED_STEPS


class BoundaryTests(unittest.TestCase):
    def test_serialization_preserves_repeated_values(self):
        value = 'İç"🐈\\\n'
        start = len((value + ':').encode())
        case = Case('tr', value + ':' + value, ((start, start + len(value.encode())),))
        for ascii_only in [True, False]:
            wrapped = serialize(case, 'msg', ascii_only)
            self.assertEqual(json.loads(wrapped.text)['msg'], case.text)
            a, b = wrapped.spans[0]
            raw = wrapped.text.encode()
            self.assertEqual(raw[a:b].decode(), json.dumps(value, ensure_ascii=ascii_only)[1:-1])
            self.assertEqual(raw.rindex(raw[a:b]), a)
            nested = serialize(wrapped, 'body', False)
            x, y = nested.spans[0]
            self.assertEqual(json.loads('"' + nested.text.encode()[x:y].decode() + '"'), raw[a:b].decode())

    def test_exact_boundaries_and_negative(self):
        cases = [Case('tr', 'ç🐈abx', ((2, 6), (6, 7), (8, 9))), Case('empty', '', ())]
        _, y = encode(cases, structured=True)
        for case, targets in zip(cases, y):
            logits = (targets * 20 - 10).tolist()
            self.assertEqual(decode_edges(case, logits), list(case.spans))

    def test_stitched_edge_logits(self):
        # The first window boundary crosses the emoji. Mask alone is one character too wide.
        case = Case('seam', 'a' * 414 + 'x🐈x.' + 'b' * 380, ((414, 420),))
        def infer(x):
            ids = x[0] - 1
            mask = (ids >= 128) | (ids == ord('x')) | (ids == ord('.'))
            starts = (ids == ord('x')) & (np.roll(ids, 1) == ord('a'))
            ends = (ids == ord('x')) & (np.roll(ids, -1) == ord('.'))
            return np.where(np.stack([mask, starts, ends]), 10., -10.)
        self.assertEqual(predict(case, infer, structured=True), [(414, 420)])
        self.assertEqual(predict(case, infer, structured=True, mask_only=True), [(414, 421)])

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Apple GPU required')
    def test_weighted_gradients(self):
        torch.manual_seed(SEED)
        cpu = Micro(structured=True)
        mps = copy.deepcopy(cpu).to('mps')
        cases = [Case('fixture', 'a' * i + 'abc', ((i, i+3),)) for i in range(1, 25)]
        x, y = encode(cases, WINDOW, structured=True)
        for net, device in [(cpu, 'cpu'), (mps, 'mps')]:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(x.to(device)), y.to(device), reduction='none',
                pos_weight=torch.tensor([[2.], [12.], [12.]], device=device))
            valid = x.to(device) != 0
            ((loss.sum(1) * valid).sum() / valid.sum()).backward()
        a, b = [torch.cat([p.grad.flatten().cpu() for p in m.parameters()]) for m in (cpu, mps)]
        self.assertLess(float((a-b).norm() / a.norm()), .001)

    @unittest.skipUnless(Path('.build/train').exists(), 'requires training data')
    def test_no_structured_overlap(self):
        held = {c.text for c in evaluation()}
        for folder in ['test', 'gold']:
            for path in Path('.build', folder).glob('*.jsonl'):
                held.update(c.text for c in read_aparte(path))
        rng = random.Random(SEED)
        data = boundary_stream(rng)
        self.assertFalse(any(next(data).text in held for _ in range(STRUCTURED_STEPS * CONTEXT_BATCH)))
