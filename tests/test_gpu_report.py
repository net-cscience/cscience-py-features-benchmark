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
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gpu-abc.json"
            meta = dict(group="abc", uuids=["a", "b"], frequency=1, begin=0, drained=10, code=0,
                        paused=False, schema="s", sources=2, wall=12, profile="p", writers=2, adaptive=False)
            path.write_text(json.dumps(meta))
            for gpu, start in (("a", 0), ("b", 2)):
                base = dict(gpu=gpu, runId=gpu, groupId="abc", schemaId="s", sourceId=gpu,
                            outcome="succeeded", frequency=1)
                events = [
                    dict(base, stage="feature", counts=dict(feature="clip", frames=4),
                         startTicks=start, endTicks=start+8),
                    dict(base, stage="source", counts=dict(frames=4, pairs=1, resultRows=4)),
                    dict(base, stage="index", counts=dict(dropped=0, throughput=dict(publishedSources=1))),
                ]
                journal = path.parent / f"index-{gpu}.jsonl"
                journal.write_text("".join(json.dumps(event) + "\n" for event in events))
            row = report(path)
            self.assertEqual(row["frames_s"], .8)
            self.assertEqual(row["overall"]["simultaneous_s"], 6)
            journal.unlink()
            with self.assertRaises(ValueError):
                report(path)

    def test_compare_requires_matched_repetitions(self):
        common = dict(coverage_sha256="hash", profile="same", slots=2, adaptive=False)
        runs = [dict(common, group=f"{i}-{n}", devices=list("ab"[:n]), wall_s=12/n)
                for n in (1, 2) for i in range(3)]
        self.assertEqual(compare(runs), 2)
        with self.assertRaises(ValueError):
            compare(runs[:-1])
        runs[0]["slots"] = 1
        with self.assertRaises(ValueError):
            compare(runs)


if __name__ == "__main__":
    unittest.main()
