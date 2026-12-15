import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_inference_uses_original_manifest_and_separate_groups(self):
        exp = self.root / "results/reef-full-v1"
        ref = exp / "runs/reef-text"
        ref.mkdir(parents=True)
        manifest = exp / "manifests/reef.jsonl"
        dataset.write_manifest(manifest, [{"id": "a"}])
        weights = self.root / "model.pt"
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
