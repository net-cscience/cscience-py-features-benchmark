import csv
import io
import runpy
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cscience.features.benchmark import ranking, study
from cscience.features.benchmark.dataset import save, write_manifest
from cscience.features.benchmark.placements import Setting, grid, normalized, placements, replay
from cscience.features.benchmark.samples import sha256

PIN = {"label": "fish", "x": 0.5, "y": 0.5, "width": 0.25, "height": 0.25}
BOX = {"label": "fish", "xyxy": [37.5, 37.5, 62.5, 62.5], "confidence": 0.8}
QUERY = {"name": "middle", "target": "b", "pins": [PIN]}
SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "run_parameter_study.py"


def frame(*detections):
    return {"width": 100, "height": 100, "detections": list(detections)}


def ranks(frames, query, settings):
    wanted = {p["label"] for p in query["pins"]}
    frames = {k: normalized(v, wanted) for k, v in frames.items()}
    samples = next(placements([query], [(0, 0)], 1, 42))[0]
    return replay(frames, query, samples, settings)[:, 0].tolist()


def table(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class ScoringTest(unittest.TestCase):
    def test_notebook_placements_are_paired_and_bounded(self):
        def sample():
            return next(placements([QUERY], [(0, 0), (0.05, 0.2), (0.1, 0.4)], 10, 123))

        exact, small, large = sample()
        self.assertEqual(exact.shape, (1, 1, 4))
        self.assertEqual(small.shape, (10, 1, 4))
        np.testing.assert_array_equal(small, sample()[1])
        np.testing.assert_allclose(large - exact, 2 * (small - exact))
        self.assertLessEqual(abs(small - exact).max(), 0.05)

    def test_agrees_with_archived_rules_including_ties_and_mixed_labels(self):
        coral = dict(BOX, label="coral")
        low = dict(BOX, confidence=0.1)
        frames = {
            "c": frame(BOX, BOX, coral),
            "b": frame(BOX, low, coral),
            "a": frame(BOX, low, coral),
            "d": frame(BOX),
        }
        for pins in (
            [PIN],
            [PIN, PIN],
            [PIN, dict(PIN, label="coral")],
            [PIN] * 3,
            [PIN, PIN, dict(PIN, label="coral")],
        ):
            query = dict(QUERY, pins=pins)
            for floor in (0.05, 0.15):
                settings = [
                    Setting(k, 0.1 if k == "center" else None, 1, "mean", floor, None) for k in ranking.RULES
                ]
                expected = [ranking.evaluate(query, frames, k, floor)["rank"] or 0 for k in ranking.RULES]
                self.assertEqual(ranks(frames, query, settings), expected)

    def test_distinct_assignment_and_aggregation(self):
        frames = {
            "a": frame(BOX, dict(BOX, confidence=0.1)),
            "b": frame(*([dict(BOX, confidence=0.4)] * 2)),
            "c": frame(BOX),
        }
        query = dict(QUERY, pins=[PIN, PIN])
        settings = [
            Setting("position_size", 0.065, 1, method, 0.05, None) for method in ("mean", "geometric")
        ]
        self.assertEqual(ranks(frames, query, settings), [2, 1])
        self.assertEqual(ranks(frames, dict(query, target="c"), settings), [0, 0])
        # Both pins can reach only the same detection on the target.
        frames["b"] = frame(BOX, dict(BOX, xyxy=[0, 0, 4, 4]))
        self.assertEqual(ranks(frames, query, settings), [0, 0])

    def test_confidence_power_zero_cannot_revive_a_filtered_box(self):
        frames = {"b": frame(dict(BOX, xyxy=[0, 0, 100, 100]))}
        settings = grid([0.1], [0], [0.05, 0.9], [None, (0.45, 0.6)], False)
        self.assertEqual(ranks(frames, QUERY, settings), [1, 0, 0, 0] * 4)
        self.assertEqual(study.metrics(np.array([[1, 2, 0, 6]]))["hit_at_5"][0], 0.5)


class StudyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name).resolve()
        self.exp = self.workspace / "results/v3c-full-v1"
        self.run = self.exp / "runs/v3c-text"
        self.run.mkdir(parents=True)
        self.queries = [QUERY, dict(QUERY, name="other", target="c"), dict(QUERY, name="miss", target="a")]
        save(self.exp / "v3c-queries.json", self.queries)
        rows = [
            {"id": k, "sha256": source} for k, source in (("a", "video1"), ("b", "video1"), ("c", "video2"))
        ]
        manifest = self.exp / "manifests/v3c.jsonl"
        write_manifest(manifest, rows)
        write_manifest(
            self.run / "predictions.jsonl",
            [dict(r, result=frame() if r["id"] == "a" else frame(BOX)) for r in rows],
        )
        self.summary = {
            "feature": "yoloe",
            "manifest_sha256": sha256(manifest),
            "connector": {"configuration": {"confidence": 0.05}},
            "samples": len(rows),
        }
        save(self.run / "summary.json", self.summary)
        self.opts = {
            "workspace": self.workspace,
            "dataset": "v3c",
            "variant": "text",
            "mode": "full",
            "name": "v1",
            "sigmas": [0.1],
            "powers": [1],
            "thresholds": [0.05],
            "penalties": [None],
            "scenarios": [(0, 0), (0.05, 0.2)],
            "trials": 3,
            "seed": 7,
        }

    def test_resume_and_invalidation(self):
        result = study.study(**self.opts)
        out = self.workspace / "studies" / result["study"]
        self.assertEqual(result["eligible_targets"], 2)
        self.assertEqual(result["settings"], 4)
        self.assertEqual(len(table(out / "metrics.csv")), 8)
        self.assertEqual(len(table(out / "per_query.csv")), 24)
        self.assertEqual(len(table(out / "coverage.csv")), 3)
        self.assertEqual([r["queries"] for r in table(out / "held_out.csv")], ["2", "1"])
        with patch.object(study, "replay", wraps=replay) as replayed:
            self.assertEqual(study.study(**self.opts), result)
            replayed.assert_not_called()
            (out / "checkpoints/0002.npz").unlink()
            self.assertEqual(study.study(**self.opts), result)
            replayed.assert_called_once()
        self.queries[0]["name"] = "renamed"
        save(self.exp / "v3c-queries.json", self.queries)
        self.assertNotEqual(study.study(**self.opts)["study"], result["study"])

    def test_holdout_does_not_pick_on_another_frame_of_the_same_video(self):
        # Both queries from video 1 favour the first setting. Video 2 favours the second.
        scores = np.array([[[1, 1], [0, 0]], [[0, 0], [1, 1]], [[1, 1], [0, 0]]])
        result = study.summarize(
            self.workspace,
            "v3c",
            "text",
            self.queries,
            {"a": "1", "b": "1", "c": "2"},
            grid([0.05], [1], [0.05], [None], False)[:2],
            [(0, 0), (0.05, 0.2)],
            1,
            scores,
        )
        self.assertAlmostEqual(result["noisy_hit_at_5"], 2 / 3)
        self.assertEqual(result["held_out_noisy_hit_at_5"], 0)
        self.assertEqual([r["setting"] for r in table(self.workspace / "held_out.csv")], ["1", "0"])

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "thresholds"):
            study.study(**dict(self.opts, thresholds=[0.01]))
        save(self.run / "summary.json", dict(self.summary, manifest_sha256="stale"))
        with self.assertRaisesRegex(ValueError, "manifest"):
            study.study(**self.opts)
        save(self.run / "summary.json", self.summary)
        (self.run / "predictions.jsonl").write_text('{"id":"x","result":{}}\n')
        with self.assertRaisesRegex(ValueError, "differ"):
            study.study(**self.opts)

    def test_cli_defaults_and_missing_collection(self):
        script = runpy.run_path(str(SCRIPT))
        args = script["parse_args"]([])
        self.assertEqual(args.datasets, ("lhe", "mvk"))
        self.assertIsNone(args.model)
        self.assertEqual(script["parse_args"](["--model", "models/reef.pt"]).model, Path("models/reef.pt"))
        for multiple, count in ((False, 720), (True, 1440)):
            self.assertEqual(
                len(grid(args.sigmas, args.powers, args.thresholds, args.penalties, multiple)), count
            )
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex(SystemExit, "1 completed"):
            script["main"](
                [
                    "--workspace",
                    str(self.workspace),
                    "--datasets",
                    "missing",
                    "v3c",
                    "--variants",
                    "text",
                    "--workers",
                    "1",
                    "--sigmas",
                    "0.08",
                    "--errors",
                    "0.05:0.2",
                    "--powers",
                    "0.25",
                    "--thresholds",
                    "0.05",
                    "--penalties",
                    "none",
                    "--trials",
                    "3",
                ]
            )
        comparison = table(next((self.workspace / "studies").glob("comparison-*.csv")))
        self.assertEqual([r["dataset"] for r in comparison], ["v3c"])
