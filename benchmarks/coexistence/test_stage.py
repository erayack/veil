"""The publication bundle must be reproducible without running either model."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from stage import HERE, stage, study


class Publication(unittest.TestCase):
    def test_pilot_bundle(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "bundle"
            stage(out)
            dataset = out / "dataset"
            with (dataset / "pilot-trials.csv").open() as f:
                rows = list(csv.DictReader(f))
            with (dataset / "pilot-samples.csv").open() as f:
                samples = list(csv.DictReader(f))
            self.assertEqual(len(rows), 20)
            self.assertEqual(len(samples), 160)
            self.assertEqual({r["study"] for r in rows + samples}, {"pilot"})
            key = lambda r: (r["block"], r["arm"])
            self.assertEqual({key(r) for r in rows}, {key(s) for s in samples})
            for r in rows:
                group = [s for s in samples if key(s) == key(r)]
                watts = sum(float(s["ane_j"]) for s in group) / sum(float(s["duration_s"]) for s in group)
                self.assertAlmostEqual(watts, float(r["ane_w"]))
            html = (out / "space/index.html").read_text()
            data = json.loads(html.split("const studies = ", 1)[1].split(";\n", 1)[0])
            self.assertEqual(list(data), ["pilot"])
            self.assertEqual(len(data["pilot"]["rows"]), 20)
            self.assertNotIn("@STUDIES@", (dataset / "README.md").read_text())
            for line in (out / "SHA256SUMS").read_text().splitlines():
                digest, name = line.split("  ")
                self.assertEqual(sha256((out / name).read_bytes()).hexdigest(), digest)
            with self.assertRaises(FileExistsError):
                stage(out)

    def test_pilot_cannot_be_relabelled(self):
        with self.assertRaisesRegex(ValueError, "protocol"):
            study(HERE / "pilot", "sustained")

    def test_partial_study_leaves_no_release(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "meta.json").write_text('{"rounds":3}')
            with self.assertRaisesRegex(ValueError, "Missing"):
                stage(root / "bundle", root)
            self.assertFalse((root / "bundle").exists())
