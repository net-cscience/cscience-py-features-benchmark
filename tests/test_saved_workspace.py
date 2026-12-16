import io
import runpy
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from cscience.features.benchmark.dataset import saved_plan

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class SavedWorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.project = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.runs = self.project / "runs"
        self.default = self.runs / "spot_benchmark"
        self.copy = self.runs / "spot_benchmark - Copy"
        self.prepare = runpy.run_path(str(EXAMPLES / "prepare_context_prompts.py"))["main"]
        self.parse = runpy.run_path(str(EXAMPLES / "run_parameter_study.py"))["parse_args"]
        for fn in (self.prepare, self.parse):
            self.enterContext(patch.dict(fn.__globals__, PROJECT=self.project, WORKSPACE=self.default))

    def plans(self, root, datasets=("lhe", "mvk"), suffix="full-v1"):
        for dataset in datasets:
            path = root / "results" / f"{dataset}-{suffix}" / "plan.json"
            path.parent.mkdir(parents=True)
            path.write_text("{}")

    def test_windows_copy_used_by_both_launchers(self):
        self.plans(self.copy)
        self.plans(self.default, ("mvk",), "smoke-v1")
        with patch.dict(self.prepare.__globals__, context_folder=unittest.mock.Mock()) as env:
            self.prepare(["--plan-only"])
            self.assertEqual([call.args[0] for call in env["context_folder"].call_args_list], [self.copy] * 2)
        self.assertEqual(self.parse([]).workspace, self.copy)
        self.assertEqual(self.parse(["--datasets", "mvk", "--mode", "smoke"]).workspace, self.default)

    def test_wrapper_and_explicit_overrides(self):
        nested = self.default / self.copy.name
        self.plans(nested)
        self.assertEqual(self.parse([]).workspace, nested)
        self.assertEqual(self.parse(["--workspace", str(self.default)]).workspace, self.default)
        with patch.dict(self.parse.__globals__, WORKSPACE=self.copy):
            self.assertEqual(self.parse([]).workspace, self.copy)

    def test_never_mix_runs_or_guess_between_matching_copies(self):
        other = self.runs / "spot_benchmark_old"
        self.plans(self.copy, ("lhe",))
        self.plans(other, ("mvk",))
        self.assertEqual(self.parse([]).workspace, self.default)
        self.plans(self.copy, ("mvk",))
        self.plans(other, ("lhe",))
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            self.parse([])
        self.assertIn(f'--workspace "{self.copy}"', errors.getvalue())
        self.assertIn(f'--workspace "{other}"', errors.getvalue())
        self.plans(self.default, ("lhe",))
        self.assertEqual(self.parse([]).workspace, self.default)

    def test_missing_plan_lists_alternative_run_and_keeps_existing_data(self):
        self.plans(self.default, ("lhe",), "full-v2")
        missing = self.default / "results/lhe-full-v1"
        with self.assertRaisesRegex(FileNotFoundError, "lhe-full-v2.*--workspace.*--run-name"):
            saved_plan(missing)
        self.assertFalse(missing.exists())
