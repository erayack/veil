"""Run with python -m unittest discover -s benchmarks/coexistence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from report import load, paired, quantile, rate_change, summarize
from run import ARMS, check_power, parse_sample, plan


SAMPLE = """ane_exporter_sample_success 1
apple_ane_commands_available 1
apple_ane_energy_available 1
ane_exporter_invalid_deltas_total 0
ane_exporter_sample_errors_total 0
ane_exporter_window_seconds 1
apple_ane_commands_total 12
apple_thermal_state 0
apple_memory_used_bytes 1000
apple_soc_energy_joules_total{domain="cpu"} 1
apple_soc_energy_joules_total{domain="gpu"} 2
apple_soc_energy_joules_total{domain="ane"} 3
apple_soc_energy_joules_total{domain="dram"} 4
"""


class Study(unittest.TestCase):
    def test_order(self):
        sequence = list(plan(3))
        self.assertEqual(len(sequence), 30)
        orders = [[a for b, a in sequence if b == i] for i in (1, 2, 3)]
        for order in orders:
            self.assertCountEqual(order, ARMS)
        self.assertEqual(orders[0], orders[1][::-1])

    def test_interlocks(self):
        with patch("run.command", return_value="Battery Power 53%"):
            with self.assertRaises(RuntimeError):
                check_power(False)
            self.assertEqual(check_power(True), "battery")
        with patch("run.command", return_value="Battery Power 39%"):
            with self.assertRaises(RuntimeError):
                check_power(True)
        for bad in ("apple_thermal_state 2", "apple_ane_commands_available 0",
                    "ane_exporter_sample_success 0", "ane_exporter_invalid_deltas_total 1",
                    "apple_ane_commands_total nan"):
            with self.assertRaises(RuntimeError):
                parse_sample(SAMPLE + bad)

    def test_histogram(self):
        hist = [[100, 50], [200, 45], [900, 5]]
        self.assertEqual([quantile(hist, p) for p in (.5, .95, .99)], [100, 200, 900])
        self.assertAlmostEqual(rate_change([100, 105, 103, 102, 95]), -5)

    def test_measured_seconds_not_trial_seconds(self):
        sample = parse_sample(SAMPLE)
        trial = dict(arm="llm-ane-paced", round=1,
                     samples=[dict(sample, end=i+1) for i in range(8)],
                     scan=dict(docs=[10]*10, latency_us=[[901, 100]]),
                     llm=dict(tokens=[13]*10, ttft_us=[1000, 2000], decode_127_us=[500000]))
        stats = summarize(trial, 10)
        self.assertEqual(stats["combined_w"], 10)
        self.assertEqual(stats["commands_s"], 12)
        self.assertEqual(stats["tokens_s"], 13)
        self.assertEqual(stats["decode_tokens_s"], 254)
        self.assertEqual(stats["ttft_ms"], 1.5)
        trial["samples"].pop()
        with self.assertRaises(ValueError):
            summarize(trial, 10)

    def test_pairing_keeps_negative_estimates(self):
        baseline = dict(arm="llm", block=1, tokens_s=100, ttft_ms=25, combined_w=8)
        row = dict(arm="llm-cpu-paced", block=1, docs_s=10, tokens_s=98, ttft_ms=30, combined_w=7.9)
        paired([dict(baseline, block=2, combined_w=11), row, baseline])
        self.assertAlmostEqual(row["delta_mj_doc"], -10)
        self.assertAlmostEqual(row["delta_tokens_pct"], -2)
        self.assertAlmostEqual(row["delta_ttft_pct"], 20)

    def test_incomplete_run_rejected(self):
        with TemporaryDirectory() as d:
            (Path(d) / "meta.json").write_text('{"rounds": 2}')
            with self.assertRaises(ValueError):
                load(Path(d))
