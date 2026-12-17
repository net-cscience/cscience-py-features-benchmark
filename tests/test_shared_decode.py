"""Synthetic checks for grouped screening, cache recovery and the independent evaluation."""

import runpy
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cscience.features.benchmark.dataset import read, save, write_manifest
from cscience.features.benchmark.optimization import shared_decode as shared
from cscience.features.benchmark.optimization.evaluation import FIXED
from cscience.features.benchmark.optimization.inputs import Gallery, digest, rows
from cscience.features.benchmark.samples import sha256

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def sample(name):
    return {"id": name, "sha256": name, "path": name}


class SharedScreenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_aliases_share_session_but_dates_differ(self):
        group = runpy.run_path(str(EXAMPLES / "spot_source_groups.py"))["source_group"]
        a = group("mvk", "Example1_Jun2024_0001.mp4")
        self.assertEqual(a, group("mvk", "Example_Jun2024_0022.mp4"))
        self.assertNotEqual(a, group("mvk", "Example_Jul2024_0022.mp4"))
        with self.assertRaises(ValueError):
            group("mvk", "unknown.mp4")

    def test_keep_development_and_exclude_test(self):
        samples = {k: sample(k) for k in "abcde"}
        split = {
            "sources": {
                k: {"role": role, "group": k, "site": "one"}
                for k, role in zip(
                    samples, ["development", "test", "reference", "reference", "reference"], strict=True
                )
            },
            "screen_groups": list("abcd"),
        }
        gallery = SimpleNamespace(samples=samples, queries=[{"target": "a"}])
        self.assertEqual(shared.screen_samples(gallery, split), [samples[k] for k in "acd"])
        self.assertEqual(len(shared.screen_samples(gallery, split, 1)), 2)
        split["sources"]["a"]["role"] = "test"
        with self.assertRaises(ValueError):
            shared.screen_samples(gallery, split)

    def test_interrupted_group_recovery_and_tamper(self):
        path = self.root / "screen-0000.json"
        records = [{"sample": sample("a")}]
        save(path, records)
        self.assertIsNone(shared.group_read(path, [sample("a")]))
        shared.group_write(path, records)
        self.assertEqual(shared.group_read(path, [sample("a")]), records)
        with self.assertRaises(ValueError):
            shared.group_read(path, [sample("b")])
        save(path, [])
        with self.assertRaises(ValueError):
            shared.group_read(path, [sample("a")])

    def test_merge_returns_manifest_order_and_rejects_changed_output(self):
        samples = {k: sample(k) for k in "ab"}
        gallery = SimpleNamespace(samples=samples)
        folder = self.root / "context-15"
        folder.mkdir()
        first, second = samples["b"], samples["a"]
        for key, value in [("screen", first), ("rest", second)]:
            shared.group_write(
                folder / f"{key}-0000.json",
                [
                    {
                        "sample": value,
                        "result": {"detections": []},
                        "raw_count": 0,
                        "inference_s": 1,
                        "postprocess_s": 0,
                        "decode_s": 1,
                        "peak_cuda_bytes": 100,
                    }
                ],
            )

        def merged():
            return shared.merge(self.root, gallery, folder.name, [first], [second], True)

        dest = merged()
        self.assertEqual([r["id"] for r in rows(dest / "predictions.jsonl")], ["a", "b"])
        self.assertEqual(read(dest / "summary.json")["samples"], 2)
        self.assertEqual(dest, merged())
        save(dest / "summary.json", {})
        with self.assertRaises(ValueError):
            merged()

    def test_holdout_runs_once_with_frozen_plan(self):
        final = runpy.run_path(str(EXAMPLES / "spot_finalists.py"))["final"]
        samples = {k: sample(k) for k in "ab"}
        gallery = Gallery(self.root, self.root, "fixture", {}, samples, [], ["label"], {})
        split = {
            "queue": list(samples.values()),
            "reviewed_groups": True,
            "sources": {k: {"site": "site", "group": k, "role": "test"} for k in samples},
        }
        targets = self.root / "targets.json"
        pin = {"label": "label", "x": 0.5, "y": 0.5}
        qs = [{"name": k, "target": k, "pins": [pin]} for k in samples]
        save(targets, {"split": digest(split), "queries": qs})
        archive = self.root / "synthetic"
        archive.mkdir()
        result = {
            "width": 100,
            "height": 100,
            "detections": [{"label": "label", "confidence": 0.1, "xyxy": [40, 40, 60, 60]}],
        }
        write_manifest(archive / "predictions.jsonl", (dict(**v, result=result) for v in samples.values()))
        save(archive / "summary.json", {})
        hashes = {k: sha256(archive / k) for k in ("summary.json", "predictions.jsonl")}
        save(archive / "receipt.json", hashes)
        item = {"fresh": True, "path": str(archive), "hashes": hashes}
        save(self.root / "finalists.json", {"text": item, "context": item})

        def score():
            final(
                gallery,
                self.root,
                targets,
                {"variant": "context", "rule": "fixed", "setting": asdict(FIXED)},
                split,
                0.05,
            )

        score()
        self.assertTrue((self.root / "final" / "paired.csv").is_file())
        with patch.dict(final.__globals__, {"evaluate": None}):
            score()
        save(targets, {"split": digest(split), "queries": qs[:1]})
        with self.assertRaises(ValueError):
            score()
