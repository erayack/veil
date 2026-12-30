import copy
from pathlib import Path
import random
import unittest

import numpy as np
import torch

from veil.data.context import SOURCES, crop, read_aparte, training_stream
from veil.inference import predict

from veil.data.corpus import TRAIN, TEST, Case, augmented, evaluation, example, fingerprint
from veil.evaluation.metrics import score
from veil.network import Micro, encode, decode


class Checks(unittest.TestCase):
    def test_fixture(self):
        cases = evaluation()
        self.assertEqual(fingerprint(cases), '4240b8e1e93609ac336753a4598ee45d8161b1e1232b0d0aa692af18c9b75557')
        self.assertFalse(set(sum(TRAIN.values(), [])) & set(sum(TEST.values(), [])))
        _, y = encode(cases)
        for c, mask in zip(cases, y):
            self.assertEqual(decode(c, (mask - .5).tolist()), list(c.spans))

    def test_no_training_row_overlap(self):
        from veil.train import STEPS, BATCH, SEED
        seen = {case.text for case in evaluation()}
        rng = random.Random(SEED)
        for _ in range(STEPS * BATCH):
            self.assertNotIn(augmented(rng).text, seen)

    @unittest.skipUnless(Path('.build/test').exists() and Path('.build/train').exists(),
                         'download both Aparte datasets to check overlap')
    def test_external_split(self):
        from veil.train import STEPS, BATCH, CONTEXT_STEPS, CONTEXT_BATCH, SEED
        held = set()
        for suite in ('chat-fresh', 'chat-fresh-json'):
            rows = list(read_aparte(f'.build/test/{suite}.jsonl'))
            self.assertEqual((len(rows), sum(len(x.spans) for x in rows)), (440, 396))
            held.update(row.text for row in rows)
        gold = Path('.build/gold/gold.jsonl')
        if gold.exists():
            rows = list(read_aparte(gold))
            self.assertEqual((len(rows), sum(len(x.spans) for x in rows)), (775, 756))
            held.update(row.text for row in rows)
        held.update(row.text for row in evaluation())
        for name in SOURCES:
            self.assertFalse(any(c.text in held for c in read_aparte(f'.build/train/{name}.jsonl')))
        rng = random.Random(SEED)
        self.assertFalse(any(augmented(rng).text in held for _ in range(STEPS * BATCH)))
        stream = training_stream(random.Random(SEED))
        self.assertFalse(any(next(stream).text in held for _ in range(CONTEXT_STEPS * CONTEXT_BATCH)))

    def test_windows(self):
        # A span crosses the first seam (416) inside a UTF-8 code point.
        c = Case('long', 'a' * 415 + '🐈' + 'x' * 250 + 'b' * 500 + 'xx',
                 ((415, 669), (1169, 1171)))

        def infer(x):
            return np.where((x[0] == ord('x') + 1) | (x[0] > 128), 1., -1.)

        self.assertEqual(predict(c, infer), list(c.spans))
        for n in (0, 1, 511, 512, 513, 831, 832, 833, 1600):
            expected = [(0, n)] if n else []
            self.assertEqual(predict(Case('test', 'x' * n, ()), infer), expected)
        with self.assertRaises(ValueError):
            predict(c, lambda _: np.full(512, np.nan))

    def test_crop_rebases_spans(self):
        c = Case('tr', 'ç' * 30 + '🐈' * 90 + 'z' * 99, ((60, 420),))
        rng = random.Random(1)
        for _ in range(100):
            view = crop(rng, c)
            self.assertLessEqual(len(view.text.encode()), 192)
            mask = [1 if ch == '🐈' else -1 for ch in view.text for _ in ch.encode()]
            self.assertEqual(decode(view, mask), list(view.spans))

    def test_masking(self):
        c = Case('tr', 'ç🐈!', ((2, 6),))
        self.assertEqual(decode(c, [-1, -1, -1, 1, -1, -1, -1]), [(2, 6)])
        partial = score([c], [[(2, 5)]])
        self.assertEqual((partial['covered'], partial['partial'], partial['missed']), (0, 1, 0))
        self.assertEqual(score([c], [[(0, 2)]])['missed'], 1)
        clean = score([Case('clean', 'abc', ())], [[]])
        for field in ('covered', 'overmasked', 'partial', 'missed'):
            self.assertEqual(clean[field], 0)
        s = score([c], [[(0, 7)]])
        self.assertEqual((s['covered'], s['exact'], s['overmasked']), (1, 0, 1))
        with self.assertRaises(ValueError):
            encode([Case('long', 'a' * 129, ())])

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Apple GPU required')
    def test_mps_gradients(self):
        torch.manual_seed(42)
        for context in (False, True):
            with self.subTest(context=context):
                self.check_gradients(context)

    def check_gradients(self, context):
        cpu = Micro(context=context)
        mps = copy.deepcopy(cpu).to('mps')
        rng = random.Random(7)
        x, y = encode([example(rng, TRAIN) for _ in range(16)])
        for net, device in [(cpu, 'cpu'), (mps, 'mps')]:
            torch.nn.functional.binary_cross_entropy_with_logits(
                net(x.to(device)), y.to(device)).backward()
        for p, q in zip(cpu.parameters(), mps.parameters()):
            torch.testing.assert_close(p.grad, q.grad.cpu(), atol=2e-5, rtol=1e-3)
