import json
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

from cscience.features.benchmark.ranking import RULES, evaluate, ordered
from cscience.features.benchmark.samples import sha256

HAS_NOTEBOOK = all(find_spec(module) for module in ("matplotlib", "ipywidgets", "ipyevents"))
if HAS_NOTEBOOK:
    from cscience.features.benchmark.visual import example, explorer, load_study


@unittest.skipUnless(HAS_NOTEBOOK, "Install the notebook extra to test the visual walkthrough")
class VisualTest(unittest.TestCase):
    def test_example_ranks(self):
        queries, runs, _ = example()
        for rule in RULES:
            with self.subTest(rule=rule):
                self.assertIsNone(evaluate(queries[0], runs["baseline"], rule, 0.05)["rank"])
                self.assertEqual(evaluate(queries[0], runs["candidate"], rule, 0.05)["rank"], 1)
        matches = ordered(queries[0], runs["candidate"])
        self.assertEqual([key for key, _ in matches], ["A", "B", "D", "F"])
        self.assertEqual(ordered(queries[0], runs["candidate"], confidence=0.85), [])

    def test_replay_without_video_checks_manifest(self):
        queries, runs, _ = example()
        frames = runs["candidate"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs/reef-candidate"
            run.mkdir(parents=True)
            manifest = root / "manifests/reef.jsonl"
            manifest.parent.mkdir()
            manifest.write_text("".join(json.dumps({"id": key}) + "\n" for key in frames))
            (root / "reef-queries.json").write_text(json.dumps(queries))
            info = {"feature": "yoloe", "manifest_sha256": sha256(manifest), "samples": len(frames)}
            (run / "summary.json").write_text(json.dumps(info))
            (run / "predictions.jsonl").write_text(
                "".join(json.dumps({"id": key, "result": row}) + "\n" for key, row in frames.items())
            )
            self.assertEqual(load_study(root, "reef"), (queries, {"candidate": frames}, {}))
            manifest.write_text(manifest.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "Expected YOLOE results"):
                load_study(root, "reef")

    def test_editor_resizes_and_restores_a_copy(self):
        queries, runs, images = example()
        original = deepcopy(queries)
        editor = explorer(queries, runs, images, default="candidate")
        selectors, rule, _, layout, results = editor.children
        pin, x, _, width, *_, reset = layout.children[1].children
        first_view = bytes(results.value)
        pin.value = 1
        x.value = 0.05
        self.assertNotEqual(first_view, bytes(results.value))
        width.value = 0.5
        self.assertEqual(rule.value, "resized")
        reset.click()
        self.assertEqual(pin.value, 0)
        pin.value = 1
        self.assertEqual(width.value, original[0]["pins"][1]["width"])
        self.assertEqual(x.value, original[0]["pins"][1]["x"])
        selectors.children[0].value = 1
        self.assertEqual(pin.value, 0)
        self.assertEqual(queries, original)
