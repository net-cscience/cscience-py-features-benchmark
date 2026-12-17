"""Synthetic top-20 and grouped object replay checks."""

import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cscience.features.benchmark.dataset import save, write_manifest

module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "spot_hit20.py"))


class TopTwentyTests(unittest.TestCase):
    def test_boundary_and_unranked(self):
        values = module["measures"](np.array([0, 1, 5, 20, 21]))
        self.assertAlmostEqual(values["hit_at_20"], 0.6)
        self.assertAlmostEqual(values["hit_at_5"], 0.4)
        self.assertAlmostEqual(values["miss_rate"], 0.2)

    def test_overlapping_and_repeated_groups_require_separate_detections(self):
        groups = {"Tool": ["shaft", "tube"], "Tube": ["tube"]}
        a = (0.1, 0.1, 0.3, 0.3, 0.9)
        b = (0.6, 0.1, 0.8, 0.3, 0.8)
        frames = {"one": {"tube": [a]}, "two": {"tube": [a], "shaft": [b]}}
        points = np.array(
            [[[0.2, 0.2, 0.2, 0.2], [0.7, 0.2, 0.2, 0.2]], [[0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]]]
        )
        for first in ["Tool", "Tube"]:
            q = {"target": "one", "pins": [{"label": first}, {"label": "Tool"}]}
            ranks = module["grouped_ranks"](frames, q, points, groups)
            self.assertEqual(ranks.tolist(), [0, 0])
            q["target"] = "two"
            self.assertEqual(module["grouped_ranks"](frames, q, points, groups).tolist(), [1, 0])

    def test_replay_preserves_completed_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q, p, g, out = (root / n for n in ["q.json", "p.jsonl", "g.json", "results"])
            save(q, [{"name": "test", "target": "frame", "pins": [{"label": "Fish", "x": 0.5, "y": 0.5}]}])
            save(g, {"Fish": ["fish", "shark"]})
            box = {"label": "shark", "xyxy": [4, 4, 6, 6], "confidence": 0.8}
            write_manifest(p, [{"id": "frame", "result": {"width": 10, "height": 10, "detections": [box]}}])
            module["compare"](p, q, g, out)
            with np.load(out / "ranks.npz", allow_pickle=False) as cache:
                self.assertEqual(cache["ranks"].shape, (1, 501))
                self.assertTrue(np.all(cache["ranks"] == 1))
            with self.assertRaises(FileExistsError):
                module["compare"](p, q, g, out)
