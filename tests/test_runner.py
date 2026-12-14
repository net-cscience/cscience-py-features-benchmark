import csv
import json
import shutil
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from cscience.features.benchmark.connectors import load, unpack
from cscience.features.benchmark.report import compare
from cscience.features.benchmark.runner import run, timing_summary
from cscience.features.benchmark.samples import decode, read_manifest, sample


@dataclass
class Info:
    device: str = "cpu"
    model_name: str = "fixture"
    configuration: dict = field(default_factory=dict)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "sample.jsonl"
        self.out = self.root / "measurements"

    def images(self):
        for index, size in enumerate([8, 8, 5]):
            Image.new("RGB", (size, size), (index, 0, 0)).save(self.root / f"{index}.png")
        shutil.copy(self.root / "0.png", self.root / "0(1).png")
        sample(self.root, self.manifest, "image", "*.png", [], 1, 1)

    def test_unique_inputs_and_changed_file(self):
        self.images()
        rows = read_manifest(self.manifest, self.root)
        self.assertEqual([r["path"] for r in rows], ["0.png", "1.png", "2.png"])
        (self.root / "1.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            read_manifest(self.manifest, self.root)

    def test_reject_paths_outside_root(self):
        self.manifest.write_text('{"id":"a","path":"../out","kind":"text","sha256":"x"}')
        with self.assertRaisesRegex(ValueError, "media path"):
            read_manifest(self.manifest, self.root)

    def test_text_inputs_keep_line_positions(self):
        (self.root / "p.txt").write_text("one\n\nβ\n", encoding="utf-8")
        sample(self.root, self.manifest, "text", "*.txt", [], 1, 1)
        rows = read_manifest(self.manifest, self.root)
        self.assertEqual([decode(self.root, row) for row in rows], ["one", "β"])
        self.assertEqual(rows[-1]["line"], 3)

    def test_batch_boundaries_warmup_and_repeats(self):
        self.images()
        calls = []

        def infer(images):
            calls.append([image.width for image in images])
            return {i: [image.getpixel((0, 0))[0]] for i, image in reversed(list(enumerate(images)))}

        def loader(feature, kind, options):
            self.assertEqual((feature, kind, options), ("clip", "image", {}))
            return Info(), infer

        summary = run(
            "clip", self.manifest, self.root, self.out, batch_size=3, warmup=1, repeat=2, loader=loader
        )
        self.assertEqual(calls, [[8, 8], [8, 8], [5], [8, 8], [5]])
        self.assertEqual((summary["batches"], summary["measured_samples"]), (4, 6))
        lines = (self.out / "predictions.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["result"] for line in lines], [[0], [1], [2]])
        with self.assertRaises(FileExistsError):
            run("clip", self.manifest, self.root, self.out, loader=loader)
        compare([self.out], self.root / "report.csv")
        with (self.root / "report.csv").open() as csvfile:
            self.assertEqual(next(csv.DictReader(csvfile))["samples"], "3")

    def test_batch_keys_and_modality(self):
        with self.assertRaisesRegex(ValueError, "keys"):
            unpack("clip", "text", {1: [1]}, 1)
        with self.assertRaisesRegex(ValueError, "supports"):
            load("asr-whisper", "image", {})

    def test_clip_spatial_preserves_item_keys(self):
        batch = SimpleNamespace(
            item_keys=(1, 0),
            base_vectors={0: [0], 1: [1]},
            regions=("a", "b"),
            vectors={i: [i] for i in range(4)},
            layout=SimpleNamespace(to_flat_index=lambda i, j: i * 2 + j),
        )
        first, second = unpack("clip-spatial", "video", batch, 2)
        self.assertEqual(first["vectors"], [[2], [3]])
        self.assertEqual(second["base_vector"], [1])

    def test_nearest_rank_percentiles(self):
        summary = timing_summary([0.3, 0.1, 0.2], 6)
        self.assertEqual(summary["p50_batch_ms"], 200)
        self.assertEqual(summary["p95_batch_ms"], 300)
        self.assertAlmostEqual(summary["samples_per_s"], 10)
