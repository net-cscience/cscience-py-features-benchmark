import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from cscience.features.benchmark import dataset, prompt_mix
from cscience.features.benchmark.samples import sha256


class PromptMixTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        folder = self.root / "templates"
        folder.mkdir()
        self.text = folder / "reef-text.npz"
        self.visual = folder / "reef-visual.npz"
        np.savez(self.text, names=["fish", "coral"], model="yoloe", embeddings=[[[2, 0], [0, 1]]])
        np.savez(self.visual, names=["coral", "fish"], model="yoloe", embeddings=[[[1, 0], [0, 3]]])

    def test_blend_by_label_after_normalizing_modalities(self):
        result = prompt_mix.mix(self.text, self.visual, 50)
        self.assertEqual(list(result["names"]), ["fish", "coral"])
        np.testing.assert_allclose(result["embeddings"], np.full((1, 2, 2), 2**-0.5))
        pure = prompt_mix.mix(self.text, self.visual, 100)
        np.testing.assert_array_equal(pure["embeddings"], [[[0, 1], [1, 0]]])
        np.savez(self.visual, names=["rock", "fish"], model="yoloe", embeddings=[[[1, 0], [0, 3]]])
        with self.assertRaisesRegex(ValueError, "matching model"):
            prompt_mix.mix(self.text, self.visual, 50)

    def experiment(self, weights):
        exp = self.root / "results/reef-full-v1"
        ref = exp / "runs/reef-text"
        ref.mkdir(parents=True)
        manifest = exp / "manifests/reef.jsonl"
        dataset.write_manifest(manifest, [{"id": "a"}])
        weights.write_bytes(b"test")
        plan = {
            "dataset": "reef",
            "frames": 1,
            "batch_size": 1,
            "group_size": 4,
            "videos": str(self.root),
            "templates": {"reef-text": sha256(self.text)},
            "model": weights.name,
            "model_sha256": sha256(weights),
            "manifest_sha256": sha256(manifest),
        }
        dataset.save(exp / "plan.json", plan)
        config = {"image_size": 640, "confidence": 0.05}
        dataset.save(ref / "summary.json", {"connector": {"device": "cpu", "configuration": config}})
        return exp, plan

    def test_first_visual_run_downloads_before_encoding_then_reuses_verified_model(self):
        weights = self.root / dataset.DEFAULT_MODEL
        exp, plan = self.experiment(weights)
        weights.unlink()
        visual_data = self.visual.read_bytes()
        self.visual.unlink()
        dataset.save(self.visual.with_name("templates-reef-visual.json"), {"images": {"fish": "crops"}})

        def download(path):
            self.assertEqual(Path(path), weights)
            weights.write_bytes(b"test")
            return path

        def encode(config, device):
            self.assertEqual(config["embedding_mode"], "use-embedding-if-exists")
            self.assertEqual(Path(config["model_name"]), weights)
            self.assertEqual(sha256(weights), plan["model_sha256"])
            self.visual.write_bytes(visual_data)

        def infer(_, out, variant):
            staged = dataset.read(out / "plan.json")
            self.assertEqual(staged["model"], str(weights))
            run = out / "runs" / f"reef-{variant}"
            run.mkdir(parents=True)
            dataset.save(
                run / "summary.json",
                {"file_sha256": {"model": sha256(weights), "templates": sha256(out / "templates/reef.npz")}},
            )

        fetch = Mock(side_effect=download)
        modules = {
            "ultralytics.utils": SimpleNamespace(SETTINGS={"weights_dir": self.root / "empty"}),
            "ultralytics.utils.downloads": SimpleNamespace(attempt_download_asset=fetch),
            "torch": SimpleNamespace(device=str),
            "cscience.features.yoloe.prompt_embeddings": SimpleNamespace(prepare_model=encode),
            "cscience.features.yoloe.yoloe_config": SimpleNamespace(
                YoloeConfig=SimpleNamespace(load_defaults=lambda overrides: overrides)
            ),
        }
        with (
            patch.dict("sys.modules", modules),
            patch.object(dataset, "DEFAULT_SHA256", plan["model_sha256"]),
            patch.object(prompt_mix, "run_worker", side_effect=infer) as worker,
        ):
            first = prompt_mix.mixed_run(self.root, exp, "reef", 25)
            prompt_mix.mixed_run(self.root, exp, "reef", 50)
            weights.unlink()
            self.assertEqual(first, prompt_mix.mixed_run(self.root, exp, "reef", 25))
            fetch.assert_called_once()
            self.assertEqual(worker.call_count, 2)

    def test_prebuilt_visual_cache_and_relocated_weights(self):
        weights = self.root / dataset.DEFAULT_MODEL
        exp, plan = self.experiment(weights)
        moved = weights.rename(self.root / "other.pt")
        with (
            patch.object(dataset, "default_weights") as fetch,
            patch.object(prompt_mix, "run_worker") as worker,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "--model"):
                prompt_mix.mixed_run(self.root, exp, "reef", 25, model="missing.pt")
            self.assertEqual(dataset.resolve_weights(plan, workspace=self.root, model=moved.name), moved)
            moved.write_bytes(b"different weights")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                prompt_mix.mixed_run(self.root, exp, "reef", 25, model=moved)
            fetch.assert_not_called()
            worker.assert_not_called()
        self.assertEqual(dataset.read(exp / "plan.json"), plan)

    def test_ultralytics_cache_reuses_only_matching_weights(self):
        cached = self.root / "weights" / dataset.DEFAULT_MODEL
        cached.parent.mkdir()
        _, plan = self.experiment(cached)
        fetch = Mock()
        modules = {
            "ultralytics.utils": SimpleNamespace(SETTINGS={"weights_dir": cached.parent}),
            "ultralytics.utils.downloads": SimpleNamespace(attempt_download_asset=fetch),
        }
        with (
            patch.dict("sys.modules", modules),
            patch.object(dataset, "DEFAULT_SHA256", plan["model_sha256"]),
        ):
            self.assertEqual(dataset.resolve_weights(plan, workspace=self.root), cached)
            cached.write_bytes(b"wrong version")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                dataset.resolve_weights(plan, workspace=self.root)
            fetch.assert_not_called()

    def test_inference_uses_original_manifest_and_separate_groups(self):
        weights = self.root / "model.pt"
        exp, plan = self.experiment(weights)
        manifest = exp / "manifests/reef.jsonl"

        def measure(out, staged, rows, videos, variant, config, group_size, batch_size):
            self.assertEqual(sha256(staged), sha256(manifest))
            self.assertEqual(rows, [{"id": "a"}])
            self.assertEqual(config["preferred_device"], "cpu")
            self.assertEqual(config["confidence"], 0.05)
            self.assertNotEqual(out, exp)
            run = out / "runs" / variant
            run.mkdir(parents=True)
            cache = out / "templates/reef.npz"
            dataset.save(
                run / "summary.json", {"file_sha256": {"templates": sha256(cache), "model": sha256(weights)}}
            )

        with (
            patch.object(prompt_mix, "run_worker", side_effect=dataset.worker) as worker,
            patch.object(dataset, "measure", side_effect=measure),
        ):
            first = prompt_mix.mixed_run(self.root, exp, "reef", 25)
            self.assertEqual(first, prompt_mix.mixed_run(self.root, exp, "reef", 25))
            worker.assert_called_once()
            self.assertNotEqual(first, prompt_mix.mixed_run(self.root, exp, "reef", 50))
        self.assertEqual(dataset.read(exp / "plan.json"), plan)
        self.assertEqual(sha256(self.text), plan["templates"]["reef-text"])
