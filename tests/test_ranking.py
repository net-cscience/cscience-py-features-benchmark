import csv
import json
import tempfile
import unittest
from pathlib import Path

from cscience.features.benchmark.ranking import evaluate, penalize, rank, score, validate
from cscience.features.benchmark.report import detector_stats

PIN = {"label": "fish", "x": 0.5, "y": 0.5}
BOX = {"label": "fish", "confidence": 0.8, "xyxy": [75, 37.5, 125, 62.5]}
QUERY = {"name": "one fish", "pins": [PIN], "target": "a"}


def frame(*boxes):
    return {"width": 200, "height": 100, "detections": list(boxes)}


class RankingTest(unittest.TestCase):
    def test_exact_location_and_size(self):
        self.assertAlmostEqual(score([PIN], frame(BOX), "iou"), 0.8)
        small = dict(PIN, width=0.125, height=0.125)
        self.assertAlmostEqual(score([small], frame(BOX), "resized"), 0.2)
        self.assertAlmostEqual(score([small], frame(BOX), "center"), 0.8)
        self.assertEqual(score([PIN], frame(BOX), "center", 0.9), 0)
        self.assertEqual(score([dict(PIN, x=0.9)], frame(BOX), "center"), 0)

    def test_pins_need_distinct_detections(self):
        self.assertEqual(score([PIN, PIN], frame(BOX), "center"), 0)
        self.assertEqual(score([PIN, PIN], frame(BOX, dict(BOX, label="shark")), "center"), 0)
        # An assignment that takes the highest score first would leave the second pin unmatched.
        result = frame(BOX, dict(BOX, xyxy=[25, 37.5, 75, 62.5]))
        self.assertGreater(score([PIN, dict(PIN, x=0.75)], result, "center"), 0)

    def test_rank_misses_ties_and_unknown_target(self):
        frames = {"b": frame(BOX), "a": frame(BOX)}
        self.assertEqual(evaluate(QUERY, frames, "iou", 0)["rank"], 1)
        self.assertIsNone(evaluate(QUERY, {"a": frame()}, "center", 0)["rank"])
        with self.assertRaisesRegex(ValueError, "Unknown target"):
            evaluate(QUERY, {"b": frame()}, "iou", 0)
        with self.assertRaisesRegex(ValueError, "width and height"):
            validate(dict(QUERY, pins=[dict(PIN, width=0.1)]))

    def test_penalty_keeps_small_boxes_and_does_not_mutate(self):
        result = frame(BOX, dict(BOX, xyxy=[0, 0, 200, 100]), dict(BOX, xyxy=[0, 0, 100, 100]))
        filtered = penalize(result, [0.25, 0.75], 0.05)
        self.assertEqual([b["confidence"] for b in filtered["detections"]], [0.8, 0.4])
        self.assertEqual(len(result["detections"]), 3)

    def test_file_outputs_and_manifest_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            queries = root / "queries.json"
            queries.write_text(json.dumps([QUERY, dict(QUERY, name="no detection", target="b")]))
            for name in ("first", "second"):
                path = root / name
                path.mkdir()
                summary = {
                    "feature": "yoloe",
                    "manifest_sha256": name,
                    "samples": 2,
                    "connector": {"configuration": {"confidence": 0.05}},
                }
                (path / "summary.json").write_text(json.dumps(summary))
                with (path / "predictions.jsonl").open("w") as file:
                    for key, value in (("a", frame(BOX)), ("b", frame())):
                        print(json.dumps({"id": key, "result": value}), file=file)
            rank([root / "first"], queries, root / "output")
            self.assertEqual(detector_stats(root / "first", 2)["empty_samples"], 1)
            with (root / "output" / "metrics.csv").open() as file:
                metrics = list(csv.DictReader(file))
            self.assertEqual(len(metrics), 3)
            self.assertEqual(float(metrics[0]["mrr"]), 0.5)
            self.assertEqual(float(metrics[0]["hit_at_5"]), 0.5)
            with self.assertRaisesRegex(ValueError, "same manifest"):
                rank([root / "first", root / "second"], queries, root / "invalid")
