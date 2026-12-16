import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cscience.features.benchmark import context_prompts, prompt_mix, study
from cscience.features.benchmark.dataset import read, save, write_manifest
from cscience.features.benchmark.samples import sha256


class ContextPromptTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exp = self.root / "results/mvk-full-v1"
        self.exp.mkdir(parents=True)
        self.media = self.root / "media"
        self.media.mkdir()
        self.templates = self.root / "templates"
        self.templates.mkdir()
        self.text = self.templates / "mvk-text.npz"
        np.savez(self.text, names=["fish", "rock"], model="demo", embeddings=[[[1, 0], [0, 1]]])
        self.weights = self.root / "weights.pt"
        self.weights.write_bytes(b"demo")

        rows = []
        for sample, color in (("query", 1), ("alias", 1), ("example", 2), ("second", 3)):
            image = self.media / f"{sample}.png"
            Image.linear_gradient("L").resize((100, 80)).point(lambda p, value=color: p + value).save(image)
            rows.append({"id": sample, "sha256": sha256(image), "kind": "image", "path": image.name})
        self.manifest = self.exp / "manifests/mvk.jsonl"
        write_manifest(self.manifest, rows)
        self.queries = self.exp / "mvk-queries.json"
        save(
            self.queries, [{"name": "Q", "target": "query", "pins": [{"label": "fish", "x": 0.5, "y": 0.5}]}]
        )
        self.plan = {
            "dataset": "mvk",
            "manifest_sha256": sha256(self.manifest),
            "videos": str(self.media),
            "templates": {"mvk-text": sha256(self.text), "mvk": "original"},
            "model": self.weights.name,
            "model_sha256": sha256(self.weights),
        }
        save(self.exp / "plan.json", self.plan)
        for variant in ("text", "supplied"):
            run = self.exp / "runs" / f"mvk-{variant}"
            run.mkdir(parents=True)
            summary = {
                "feature": "yoloe",
                "samples": len(rows),
                "manifest_sha256": sha256(self.manifest),
                "file_sha256": {
                    "model": sha256(self.weights),
                    "templates": sha256(self.text) if variant == "text" else "original",
                },
                "connector": {"device": "cpu", "configuration": {"image_size": 640, "confidence": 0.05}},
            }
            save(run / "summary.json", summary)
            preds = []
            for row, conf in zip(rows, (1.0, 0.99, 0.8, 0.6), strict=True):
                boxes = [
                    {"label": "fish", "xyxy": [0, 0, 100, 80], "confidence": 1.0},
                    {"label": "fish", "xyxy": [0, 0, 4, 4], "confidence": 1.0},
                    {"label": "fish", "xyxy": [3.1, 1.8, 20.2, 18], "confidence": conf},
                ]
                if variant == "supplied":
                    boxes.append({"label": "rock", "xyxy": [10, 30, 40, 50], "confidence": conf})
                preds.append({**row, "result": {"width": 100, "height": 80, "detections": boxes}})
            write_manifest(run / "predictions.jsonl", preds)

    def prepare(self, **kwargs):
        return context_prompts.context_folder(self.root, self.exp, "mvk", **kwargs)

    def test_near_full_rate_counts_frames_before_ranking_filters(self):
        result = study.study(
            self.root,
            "mvk",
            "text",
            "full",
            "v1",
            sigmas=[0.1],
            powers=[1],
            thresholds=[0.05],
            penalties=[(0.45, 0.6)],
            scenarios=[(0, 0), (0.05, 0.2)],
            trials=2,
            seed=42,
        )
        self.assertEqual(result["near_full_frame_rate"], 1)
        self.assertEqual(result["prompt_selection"], "")

    def test_plan_without_videos_then_export_matching_pixels_and_keep_edits(self):
        path = self.prepare(count=2, plan_only=True, videos=self.root / "missing")
        data = read(path)
        fish = data["classes"]["fish"]
        self.assertEqual([row["id"] for row in fish], ["example", "second"])
        self.assertEqual(fish[0]["xyxy"], [3, 1, 21, 18])
        self.assertEqual(data["classes"]["rock"][0]["variant"], "supplied")
        first = self.prepare(count=2)
        item = read(first / "templates-mvk-context.json")["regions"]["fish"][0]
        crops = read(first / "templates-mvk-matched-crop.json")["images"]
        with Image.open(first / item["image"]) as frame, Image.open(first / crops["fish"] / "00.png") as crop:
            self.assertEqual(frame.size, (100, 80))
            np.testing.assert_array_equal(np.asarray(frame.crop(item["xyxy"])), np.asarray(crop))
        self.assertIn("<rect", (first / "review.html").read_text(encoding="utf-8"))
        self.assertEqual(self.prepare(), first)
        fish[0]["xyxy"] = [10, 10, 32, 42]
        save(path, data)
        with self.assertRaisesRegex(FileNotFoundError, "materialize"):
            self.prepare()
        second = self.prepare(count=2)
        self.assertNotEqual(first, second)
        self.assertEqual(
            read(second / "templates-mvk-context.json")["regions"]["fish"][0]["xyxy"], fish[0]["xyxy"]
        )
        self.assertEqual(read(first / "selection.json")["classes"]["fish"][0]["xyxy"], item["xyxy"])
        (second / item["image"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "files changed"):
            self.prepare()

    def test_entire_query_video_excluded_even_when_selection_or_queries_change(self):
        path = self.prepare(count=1, plan_only=True)
        data = read(path)
        data["classes"]["fish"][0]["id"] = "alias"
        save(path, data)
        with self.assertRaisesRegex(ValueError, "query video"):
            self.prepare(count=1)
        data["classes"]["fish"][0]["id"] = "example"
        save(path, data)
        self.prepare(count=1)
        query = read(self.queries)
        query[0]["target"] = "example"
        save(self.queries, query)
        with self.assertRaisesRegex(ValueError, "query video"):
            self.prepare()

    def test_invalid_edits_and_source_changes_cannot_publish_partial_sets(self):
        with self.assertRaisesRegex(ValueError, "rock"):
            self.prepare(count=2, variants=("text",))
        path = self.prepare(count=1, plan_only=True)
        data = read(path)
        data["classes"]["fish"][0]["xyxy"] = [0, 0, 110, 15]
        save(path, data)
        with self.assertRaisesRegex(ValueError, "Invalid xyxy"):
            self.prepare(count=1)
        (self.media / "example.png").write_bytes(b"new video")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.prepare(count=1)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_same_vectors_have_separate_runs_and_replay_without_weights_or_videos(self):
        folder = self.prepare(count=1)
        for source in ("matched-crop", "context"):
            (folder / f"mvk-{source}.npz").write_bytes(self.text.read_bytes())

        def infer(_, out, variant):
            run = out / "runs" / f"mvk-{variant}"
            run.mkdir(parents=True)
            save(
                run / "summary.json",
                {
                    "file_sha256": {
                        "model": sha256(self.weights),
                        "templates": sha256(out / "templates/mvk.npz"),
                    }
                },
            )

        def run(source):
            return prompt_mix.mixed_run(self.root, self.exp, "mvk", 25, source=source)

        with patch.object(prompt_mix, "run_worker", side_effect=infer) as worker:
            cropped = run("matched-crop")
            full = run("context")
            self.assertNotEqual(cropped, full)
            self.assertEqual(read(full.parents[1] / "plan.json")["mix"]["selection"], folder.name)
            self.weights.unlink()
            self.media.rename(self.root / "offline")
            self.assertEqual(full, run("context"))
            self.assertEqual(cropped, run("matched-crop"))
            self.assertEqual(worker.call_count, 2)

    def test_study_cli_runs_both_sources_on_both_datasets(self):
        script = Path(__file__).resolve().parents[1] / "examples/run_parameter_study.py"
        with (
            patch("cscience.features.benchmark.study.study") as study,
            patch("cscience.features.benchmark.study.comparison"),
        ):
            runpy.run_path(str(script))["main"](
                [
                    "--variants",
                    "text",
                    "--prompt-sources",
                    "matched-crop",
                    "context",
                    "--visual-percent",
                    "25",
                    "100",
                ]
            )
        self.assertEqual(
            [(c.kwargs["dataset"], c.kwargs["variant"]) for c in study.call_args_list],
            [
                (d, v)
                for d in ("lhe", "mvk")
                for v in ("text", "matched-crop-25", "matched-crop-100", "context-25", "context-100")
            ],
        )
