import json
from pathlib import Path
import tempfile
import unittest

from cscience.features.benchmark.gpu_report import compare, intervals, report


class GpuReportTests(unittest.TestCase):
    def test_work_wall_and_overlap(self):
        result = intervals([("a", 0, 8), ("b", 2, 10)], 1)
        self.assertEqual(result, dict(work_s=16, active_s=10, simultaneous_s=6))
        self.assertEqual(intervals([("a", 0, 3), ("b", 3, 6)], 1)["simultaneous_s"], 0)
        self.assertEqual(intervals([("a", 0, 3), ("a", 2, 6)], 1)["simultaneous_s"], 0)

    def test_reconciliation(self):
        for devices in (["a", "b"], ["a", "a"]):
            with self.subTest(devices=devices):
                self._reconcile(devices)

    def _reconcile(self, devices):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gpu-abc.json"
            meta = dict(group="abc", uuids=sorted(set(devices)), frequency=1, begin=0, drained=10, code=0,
                        paused=False, schema="s", sources=2, wall=12, profile="p", writers=2, adaptive=False,
                        workers=[dict(pid=i+1, slot=i, uuid=gpu) for i, gpu in enumerate(devices)],
                        extractors=dict(adaptive=False, min=2, max=2))
            path.write_text(json.dumps(meta))
            for i, gpu in enumerate(devices):
                start = 2 * i
                base = dict(gpu=gpu, pid=i+1, runId=f"run-{i}", groupId="abc", schemaId="s", sourceId=f"s-{i}",
                            outcome="succeeded", frequency=1)
                events = [
                    dict(base, stage="feature", counts=dict(feature="clip", frames=4),
                         startTicks=start, endTicks=start+8),
                    dict(base, stage="source", counts=dict(frames=4, pairs=1, resultRows=4)),
                    dict(base, stage="index", counts=dict(dropped=0, throughput=dict(publishedSources=1))),
                ]
                journal = path.parent / f"index-{i}.jsonl"
                journal.write_text("".join(json.dumps(event) + "\n" for event in events))
            row = report(path)
            self.assertEqual(row["frames_s"], .8)
            self.assertEqual(row["overall"]["simultaneous_s"], 6)
            self.assertEqual(row["placement"], devices)
            self.assertEqual(row["devices"], sorted(set(devices)))
            original = journal.read_text()
            journal.write_text(original.replace('"pid": 2', '"pid": 1'))
            with self.assertRaises(ValueError):
                report(path)
            journal.write_text(original.replace('"pid": 2', '"pid": 3', 1))
            with self.assertRaises(ValueError):
                report(path)
            journal.unlink()
            with self.assertRaises(ValueError):
                report(path)

    def test_compare_requires_matched_repetitions(self):
        common = dict(coverage_sha256="hash", profile="same", slots=2, adaptive=False)
        runs = [dict(common, group=f"{i}-{n}", placement=list("ab"[:n]), extractors=dict(adaptive=False), wall_s=12/n)
                for n in (1, 2) for i in range(3)]
        self.assertEqual(compare(runs), 2)
        with self.assertRaises(ValueError):
            compare(runs[:-1])
        for run in runs[3:]:
            run["placement"] = ["a", "a"]
        self.assertEqual(compare(runs), 2)
        runs[0]["extractors"]["adaptive"] = True
        with self.assertRaises(ValueError):
            compare(runs)
        runs[0]["extractors"]["adaptive"] = False
        runs[0]["slots"] = 1
        with self.assertRaises(ValueError):
            compare(runs)


if __name__ == "__main__":
    unittest.main()
