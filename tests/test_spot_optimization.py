"""Synthetic galleries only. No media, GPU or optional connector needed."""

import csv
import io
import json
import runpy
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cscience.features.benchmark import study
from cscience.features.benchmark.dataset import DEFAULT_SHA256, read, save, write_manifest
from cscience.features.benchmark.optimization import evaluation, inputs, prototypes, review
from cscience.features.benchmark.placements import geometry, normalized, replay
from cscience.features.benchmark.samples import sha256

SCRIPT = Path(__file__).resolve().parents[1] / "examples/run_spot_optimization.py"
PIN = {"label": "fish", "x": 0.5, "y": 0.5, "width": 0.2, "height": 0.2}
BOX = {"label": "fish", "xyxy": [40, 40, 60, 60], "confidence": 0.19}
Q = {"name": "06", "pins": [PIN], "target": "a"}


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class SelectionTest(unittest.TestCase):
    def test_filter_before_selection_and_equal_query_weight(self):
        settings = [
            replace(evaluation.FIXED, confidence=0.25),
            evaluation.FIXED,
            replace(evaluation.FIXED, power=1),
        ]
        ranks = np.array(
            [[[1] * 6, [0] * 6, [2] * 6], [[1] * 6, [0] * 6, [2] * 6], [[1] * 6, [4] * 6, [0] * 6]]
        )
        videos = ["left", "left", "right"]
        choose = evaluation.choose_folds
        np.testing.assert_array_equal(choose(ranks, settings, videos), [0, 0, 0])
        ids = choose(ranks, settings, videos, 0.05)
        np.testing.assert_array_equal(ids, [1, 1, 2])
        scores = evaluation.scores(ranks[np.arange(3), ids])
        self.assertEqual(scores["noisy_mrr"].mean(), 0)
        self.assertEqual(scores["exact_miss_rate"].mean(), 1)
        ranks[0, 1] = 1
        self.assertEqual(evaluation.scores(ranks[np.arange(3), ids])["noisy_hit_at_5"].mean(), 1 / 3)
        self.assertIsNone(choose(ranks, settings, ["a"] * 3))

    def test_mrr_then_exact_then_grid_order(self):
        settings = [evaluation.FIXED] * 4
        ranks = np.tile(np.array([[1] + [4] * 5, [2] + [2] * 5, [1] + [2] * 5, [1] + [2] * 5]), (2, 1, 1))
        np.testing.assert_array_equal(evaluation.choose_folds(ranks, settings, ["a", "b"]), [2, 2])

    def test_uncertainty_resamples_groups(self):
        interval = evaluation.paired_interval
        self.assertEqual(interval([0.1, 0.1], ["same"] * 2), (None, None))
        self.assertEqual(interval([1, 1, -1], ["a", "a", "b"]), (-1, 1))
        self.assertEqual(interval([1, -1, 0], ["a", "a", "b"]), (0, 0))

    def test_cutoff_missing_wrong_and_ranking(self):
        hard = evaluation.CONTROLS["hard-25"]
        fish = {"fish": [(0.4, 0.4, 0.6, 0.6, 0.19)]}
        why = evaluation.diagnostics
        self.assertEqual(why(Q, fish, hard, 0)[0], "cutoff rejection")
        self.assertEqual(why(Q, {}, hard, 0)[0], "missing class")
        self.assertEqual(why(dict(Q, pins=[PIN, PIN]), fish, hard, 0)[0], "too few instances")
        self.assertEqual(why(Q, {"fish": [(0, 0, 0.1, 0.1, 0.9)]}, hard, 0)[0], "wrong location")
        self.assertEqual(why(Q, fish, evaluation.FIXED, 6)[0], "ranking loss")

    def test_canonical_suppression_and_repeated_pins(self):
        a = dict(BOX, label="id0")
        b = dict(BOX, label="id1", confidence=0.8)
        adjacent = dict(a, xyxy=[55, 40, 75, 60])
        mapping = {"id0": "fish", "id1": "fish"}
        pins = np.array([[[0.5, 0.5, 0.2, 0.2], [0.65, 0.5, 0.2, 0.2]]])
        for boxes, rank in [([a, b], 0), ([a, b, adjacent], 1)]:
            kept = prototypes.canonical(boxes, mapping)
            self.assertEqual(kept[0]["confidence"], 0.8)
            values = normalized({"detections": kept, "width": 100, "height": 100}, {"fish"})
            chosen = [evaluation.FIXED, evaluation.CONTROLS["geometric"]]
            result = replay({"a": values}, dict(Q, pins=[PIN, PIN]), pins, chosen)
            np.testing.assert_array_equal(result[:, 0], [rank, rank])

    def test_size_tolerance_does_not_move_center(self):
        box = np.array([[0.4, 0.4, 0.6, 0.6, 0.7]]).T
        pin = np.array([[0.5, 0.5, 0.1, 0.1]])
        scores = [
            geometry(box, pin, rule, 0.065).item()
            for rule in ("size_relaxed", "position_size", "size_strict")
        ]
        np.testing.assert_allclose(scores, [0.5, 0.25, 0.0625])


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.workspace = self.root / "runs" / "spot_benchmark - Copy"
        self.out = self.root / "out"
        self.exp = self.workspace / "results" / "reef-full-v1"
        self.launch = runpy.run_path(str(SCRIPT))
        self.args = [
            "--mode",
            "replay",
            "--workspace",
            str(self.workspace),
            "--datasets",
            "reef",
            "--output",
            str(self.out),
            "--resume",
        ]
        self.samples = [
            {
                "id": chr(97 + i),
                "sha256": inputs.digest(i),
                "kind": "video",
                "path": f"site{i % 2}/{i}.mp4",
                "time_s": 0.5,
            }
            for i in range(28)
        ]
        manifest = self.exp / "manifests" / "reef.jsonl"
        write_manifest(manifest, self.samples)
        save(
            self.exp / "reef-queries.json",
            [Q, dict(Q, name="07", target="b"), dict(Q, name="08", target="c")],
        )
        templates = self.workspace / "templates"
        templates.mkdir()
        hashes = {}
        for name in ["reef", "reef-text"]:
            cache = templates / (name + ".npz")
            np.savez(
                cache, names=["fish", "rock"], model="yoloe-26x", embeddings=np.eye(2, dtype=np.float32)[None]
            )
            hashes[name] = sha256(cache)
        self.plan = {
            "manifest_sha256": sha256(manifest),
            "dataset": "reef",
            "templates": hashes,
            "model_sha256": DEFAULT_SHA256,
            "frames": 1,
            "videos": "missing",
        }
        save(self.exp / "plan.json", self.plan)
        for variant in ["text", "supplied"]:
            folder = self.exp / "runs" / f"reef-{variant}"
            folder.mkdir(parents=True)
            key = "reef" if variant == "supplied" else "reef-text"
            save(
                folder / "summary.json",
                {
                    "feature": "yoloe",
                    "samples": len(self.samples),
                    "file_sha256": {"model": DEFAULT_SHA256, "templates": hashes[key]},
                    "manifest_sha256": sha256(manifest),
                    "connector": {"configuration": {"confidence": 0.05, "image_size": 640}},
                },
            )
            large = dict(BOX, label="rock", xyxy=[0, 0, 100, 100])
            write_manifest(
                folder / "predictions.jsonl",
                [
                    dict(
                        r,
                        result={
                            "width": 100,
                            "height": 100,
                            "detections": [large, large] if r["id"] == "c" else [BOX, large, large],
                        },
                    )
                    for r in self.samples
                ],
            )
            with redirect_stdout(io.StringIO()):
                out = study.study(
                    self.workspace,
                    "reef",
                    variant,
                    "full",
                    "v1",
                    [0.065],
                    [0.25],
                    [0.05, 0.25],
                    [None],
                    inputs.SCENARIOS,
                    inputs.TRIALS,
                    inputs.SEED,
                )
                study.comparison(self.workspace, [out])
        self.gallery = inputs.Gallery.open(self.workspace, "reef", "full-v1")

    def execute(self, *more):
        with redirect_stdout(io.StringIO()):
            self.launch["main"]([*self.args, *more])

    def test_paths_and_read_only_preflight(self):
        self.assertEqual(inputs.find_workspace(self.root, None, ["reef-full-v1"]), self.workspace)
        other = self.root / "runs" / "spot_benchmark"
        shutil.copytree(self.workspace, other)
        with self.assertRaisesRegex(ValueError, "--workspace"):
            inputs.find_workspace(self.root, None, ["reef-full-v1"])
        self.assertEqual(inputs.video_root(self.root, self.plan, self.workspace, "reef"), self.root)
        self.execute("--preflight")
        self.assertFalse(self.out.exists())
        with self.assertRaises(SystemExit):
            self.execute("--datasets", "missing", "--preflight")
        self.assertFalse(self.out.exists())

    def test_checkpoints_without_predictions_and_no_torch(self):
        (self.exp / "runs").rename(self.root / "offline")
        with patch.dict(sys.modules, {"torch": None}):
            self.execute()
        result = table(self.out / "reef/comparison.csv")
        self.assertEqual({r["rule"] for r in result}, {"floor-05", "saved-selector", "fixed", "hard-25"})
        self.assertTrue(all(not r["eligible_targets"] for r in result))
        self.assertFalse((self.out / "reef/errors.csv").exists())

    def test_partial_checkpoint_resume_and_coverage(self):
        studies = inputs.saved_studies(self.gallery)
        (studies["text", ""][0] / "checkpoints" / "0002.npz").unlink()
        before = {p: sha256(p) for p in self.workspace.rglob("*") if p.is_file()}
        self.execute()
        folder = self.out / "reef"
        large = [r for r in table(folder / "coverage.csv") if r["label"] == "rock"]
        self.assertEqual([int(r["large_frames"]) for r in large], [28, 28])
        self.assertTrue(all(r["eligible_targets"] == "2" for r in table(folder / "comparison.csv")))
        errors = [r["reason"] for r in table(folder / "errors.csv") if r["rule"] == "hard-25"]
        self.assertEqual(errors.count("cutoff rejection"), 4)
        checkpoint = next(folder.glob("checkpoints/*/0002-all.npz"))
        checkpoint.write_bytes(b"partial")
        self.execute()
        self.assertEqual(evaluation.read_ranks(checkpoint, 14, 28).shape, (14, 501))
        self.assertEqual(before, {p: sha256(p) for p in self.workspace.rglob("*") if p.is_file()})
        self.assertIn("Exploratory", (folder / "report.html").read_text())
        self.assertFalse(read(folder / "candidate.json")["recommend_default"])
        (studies["text", ""][0] / "checkpoints" / "0001.npz").write_bytes(b"corrupt")
        with self.assertRaises(SystemExit):
            self.execute()

    def test_source_groups_and_sealed_final(self):
        meta = {r["sha256"]: {"group": r["id"], "site": r["path"].split("/")[0]} for r in self.samples}
        meta[self.samples[3]["sha256"]]["group"] = "a"
        with self.assertRaisesRegex(ValueError, "overlaps"):
            review.split_sources(self.gallery, {self.samples[3]["sha256"]}, meta)
        save(self.root / "reef.json", meta)
        self.args += ["--groups", str(self.root)]
        self.execute()
        directory = self.out / "reef"
        split = read(directory / "split.json")
        self.assertEqual(len(split["queue"]), 20)
        self.assertFalse({"a", "b", "c", "d"} & {s["id"] for s in split["queue"]})
        questions = [dict(Q, target=s["id"], name=s["id"]) for s in split["queue"]]
        data = {"split": inputs.digest(split), "queries": questions}
        save(directory / "targets.json", data)
        self.execute("--final")
        self.execute("--final")
        with self.assertRaises(SystemExit):
            self.execute()
        save(directory / "targets.json", dict(data, queries=questions[:1]))
        with self.assertRaises(SystemExit):
            self.execute("--final")
        with self.assertRaises(ValueError):
            review.reviewed_queries(dict(data, queries=[Q]), self.gallery, split)

    def test_prototypes_follow_text_order_and_normalize(self):
        text = self.workspace / "templates/reef-text.npz"
        examples = {"rock": [[0, 3]], "fish": [[1, 0], [2, 0], [0, 1]]}
        mean, _ = prototypes.blend(text, examples, 100, 1)
        np.testing.assert_allclose(mean["embeddings"][0, 0], [2 / np.sqrt(5), 1 / np.sqrt(5)], rtol=1e-6)
        bank, mapping = prototypes.blend(text, examples, 25, 3)
        self.assertEqual(list(mapping.values()), ["fish", "fish", "rock"])
        np.testing.assert_allclose(np.linalg.norm(bank["embeddings"], axis=-1), 1, rtol=1e-6)
        with self.assertRaises(ValueError):
            prototypes.blend(text, {"rock": [[0, 3]]}, 25, 1)
        text.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "cache"):
            inputs.Gallery.open(self.workspace, "reef", "full-v1")

    def test_review_queue_excludes_detector_data(self):
        split = review.split_sources(self.gallery, set())
        directory = self.root / "reviewable"
        directory.mkdir()
        with (
            patch.object(review, "inventory"),
            patch.object(review, "decode", return_value=Image.new("RGB", (100, 100))),
            patch.object(review, "propose", return_value={}),
            self.assertRaisesRegex(ValueError, "Review all classes"),
        ):
            review.review(self.gallery, split, self.root, directory)
        page = (directory / "review/index.html").read_text()
        payload = json.loads(page.split('id="data">')[1].split("</script>")[0])
        self.assertNotIn("detections", json.dumps(payload))
        self.assertEqual(payload["queue"], split["queue"])

    def test_reject_stale_predictions_and_changed_metadata(self):
        summary = self.exp / "runs/reef-text/summary.json"
        save(summary, dict(read(summary), decode_s=22))
        with self.assertRaises(SystemExit):
            self.execute()
        save(self.exp / "plan.json", dict(self.plan, model_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            inputs.Gallery.open(self.workspace, "reef", "full-v1")

    def test_mixed_inputs_bind_pixels_and_selection(self):
        # Use a real saved mix layout and a matching plan ID. Never re-encode the images during replay.
        root = self.workspace / "prompts" / self.exp.name
        root.mkdir(parents=True)
        obj = {"id": "d", "size": [100, 100], "xyxy": [5, 5, 25, 25], "confidence": 0.9, "variant": "text"}
        classes = {"fish": [obj], "rock": [dict(obj, id="e")]}
        data = {"manifest_sha256": self.plan["manifest_sha256"], "classes": classes}
        save(root / "selection.json", data)
        sid = sha256(root / "selection.json")[:16]
        folder = root / sid
        with (
            patch("cscience.features.benchmark.context_prompts.read_manifest"),
            patch(
                "cscience.features.benchmark.context_prompts.decode",
                return_value=Image.new("RGB", (100, 100)),
            ),
        ):
            review.export(
                self.gallery,
                classes,
                review.split_sources(self.gallery, {r["sha256"] for r in self.samples[3:5]}),
                self.root,
                folder,
            )
        self.assertEqual(inputs.verify_selection(self.gallery, sid), {r["sha256"] for r in self.samples[3:5]})
        for source in ("context", "matched-crop"):
            mix = {
                "plan": self.plan,
                "prompt_source": source,
                "percent": 25,
                "selection": sid,
                "device": "cpu",
                "visual_sha256": inputs.digest(source),
            }
            base = self.workspace / "mixes" / self.exp.name / f"{source}-25-{inputs.digest(mix)[:16]}"
            path = base / "runs/reef-supplied"
            shutil.copytree(self.exp / "runs/reef-supplied", path)
            save(base / "plan.json", dict(self.plan, mix=mix))
            with (
                redirect_stdout(io.StringIO()),
                patch("cscience.features.benchmark.prompt_mix.mixed_run", return_value=path),
            ):
                study.study(
                    self.workspace,
                    "reef",
                    source + "-25",
                    "full",
                    "v1",
                    [0.065],
                    [0.25],
                    [0.05, 0.25],
                    [None],
                    inputs.SCENARIOS,
                    inputs.TRIALS,
                    inputs.SEED,
                    visual_percent=25,
                    prompt_source=source,
                )
        self.execute()
        self.assertEqual(
            {r["variant"] for r in table(self.out / "reef/comparison.csv")},
            {"text", "supplied", "matched-crop-25", "context-25"},
        )
        crop = folder / "crops/00/00.png"
        Image.new("RGB", (20, 20), "red").save(crop)
        sums = read(folder / "checksums.json")
        sums["crops/00/00.png"] = sha256(crop)
        save(folder / "checksums.json", sums)
        with self.assertRaisesRegex(ValueError, "pixels"):
            inputs.verify_selection(self.gallery, sid)

    def test_exclusive_writer_and_protected_roots(self):
        writer = self.launch["writer"]
        with writer(self.out, True), self.assertRaises(OSError), writer(self.out, True):
            self.fail("Concurrent writer was admitted")
        with self.assertRaisesRegex(ValueError, "separate"):
            self.execute("--output", str(self.exp))
        self.assertFalse((self.exp / ".writer").exists())

    def test_interrupted_verified_group(self):
        from cscience.features.benchmark import dataset

        out = self.root / "inference"
        manifest = out / "samples.jsonl"
        data = self.samples[:2]
        write_manifest(manifest, data)
        calls = []

        def fake_run(feature, path, root, result, **kwargs):
            calls.append(path.stem)
            if len(calls) == 2:
                raise InterruptedError
            result.mkdir()
            save(result / "summary.json", {"samples": 1, "manifest_sha256": sha256(path)})
            (result / "batches.csv").write_text("complete")
            (result / "predictions.jsonl").write_text("complete")

        def run():
            dataset.measure(out, manifest, data, self.root, "fixture", {}, 1, 1, verify_groups=True)

        with patch.object(dataset.runner, "run", side_effect=fake_run), patch.object(dataset, "merge"):
            with self.assertRaises(InterruptedError):
                run()
            run()
            self.assertEqual(calls, ["00001", "00002", "00002"])
            (out / "groups/fixture/00001/predictions.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed inference"):
                run()
