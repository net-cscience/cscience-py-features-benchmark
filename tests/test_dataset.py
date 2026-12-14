import csv
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from cscience.features.benchmark import dataset
from cscience.features.benchmark.samples import sha256


@dataclass
class Info:
    configuration: dict
    model_name: str
    device: str = "cpu"


@dataclass
class Detection:
    confidence: float
    label: str = "fish"
    xyxy: tuple = (40, 40, 60, 60)


@dataclass
class Result:
    detections: list[Detection]
    width: int = 100
    height: int = 100


class DatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.videos = self.root / "videos"
        self.videos.mkdir()
        for name in ("a.mp4", "b.mp4", "c.MP4"):
            (self.videos / name).write_text(name)
        self.enterContext(
            patch("cscience.features.benchmark.samples.positions", return_value=[{"time_s": 1}])
        )

    def test_smoke_prioritizes_references_and_skips_duplicate_files(self):
        (self.videos / "d.mp4").write_text("c.MP4")
        refs = [{"target": "c.MP4#0001"}, {"target": "d.mp4#0001"}]
        smoke = dataset.select(self.videos, 1, "smoke", ("*.mp4",), refs)
        full = dataset.select(self.videos, 1, "full", ("*.mp4",), refs)
        self.assertEqual([row["path"] for row in smoke], ["c.MP4", "a.mp4"])
        self.assertEqual([row["path"] for row in full], ["a.mp4", "b.mp4", "c.MP4"])

    def test_reference_follows_content_and_time(self):
        row = {"sha256": "digest", "id": "new/file.mp4#0002", "time_s": 5.0}
        ref = {"name": "fish", "pins": [], "sha256": "digest", "time_s": 5.0, "target": "old.mp4#0002"}
        queries = dataset.match_queries([ref, dict(ref, time_s=6), dict(ref, sha256="other")], [row])
        self.assertEqual(queries, [{"name": "fish", "pins": [], "target": row["id"]}])

    def test_interruption_resume_and_global_ranking(self):
        templates = self.root / "templates"
        templates.mkdir()
        for cache in ("reef.npz", "reef-text.npz"):
            (templates / cache).write_bytes(cache.encode())
        model = self.root / dataset.DEFAULT_MODEL
        model.write_bytes(b"model")
        self.enterContext(patch.object(dataset.shutil, "which", return_value="ffmpeg"))
        self.enterContext(patch.object(dataset.connectors, "installed", return_value="fixture"))
        self.enterContext(patch.object(dataset.runner, "media_command", return_value=b"ffmpeg fixture"))
        self.enterContext(patch.object(dataset.runner, "decode", side_effect=lambda root, row: row["path"]))
        processed = []

        def infer(files):
            processed.extend(files)
            if "b.mp4" in files and processed.count("b.mp4") == 1:
                raise InterruptedError
            return {i: Result([Detection(0.9 if file == "b.mp4" else 0.5)]) for i, file in enumerate(files)}

        def load(feature, kind, options):
            return Info(options, str(model)), infer

        self.enterContext(patch.object(dataset.connectors, "load", side_effect=load))
        workers = self.enterContext(patch.object(dataset, "run_worker", side_effect=dataset.worker))
        options = {
            "workspace": self.root,
            "videos": self.videos,
            "dataset": "reef",
            "mode": "full",
            "name": "test",
            "frames": 1,
            "patterns": ("*.mp4",),
            "group_size": 1,
            "batch_size": 1,
            "device": "cpu",
            "model": model,
        }
        out = self.root / "results/reef-full-test"
        with self.assertRaises(InterruptedError):
            dataset.benchmark(**options)
        self.assertTrue((out / "groups/reef-supplied/00001/summary.json").exists())
        self.assertFalse((out / "groups/reef-supplied/00002").exists())
        self.assertFalse((out / "report.csv").exists())
        before_restart = len(processed)
        dataset.benchmark(**options)
        self.assertEqual(processed[before_restart], "b.mp4")
        self.assertTrue((out / "report.csv").exists())
        self.assertFalse((out / "metrics.csv").exists())
        summary = dataset.read(out / "runs/reef-supplied/summary.json")
        self.assertEqual(summary["manifest_sha256"], sha256(out / "manifests/reef.jsonl"))
        self.assertEqual((summary["groups"], summary["sources"], summary["samples"]), (3, 3, 3))
        self.assertEqual(summary["detections_by_label"], {"fish": 3})

        workers.reset_mock()
        pin = {"label": "fish", "x": 0.5, "y": 0.5}
        dataset.save(out / "reef-queries.json", [{"name": "fish", "target": "a.mp4#0001", "pins": [pin]}])
        dataset.benchmark(**options)
        workers.assert_not_called()
        with (out / "ranks.csv").open() as f:
            results = list(csv.DictReader(f))
        self.assertEqual(len(results), 6)
        self.assertEqual({r["rank"] for r in results}, {"2"})
        self.assertEqual({r["best_id"] for r in results}, {"b.mp4#0001"})

        (templates / "reef.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "fresh --run-name"):
            dataset.benchmark(**options)
