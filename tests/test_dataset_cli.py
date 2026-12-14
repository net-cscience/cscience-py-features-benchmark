import io
import os
import runpy
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cscience.features.benchmark import cli, dataset

PROJECT = Path(__file__).resolve().parents[1]


class DatasetCliTest(unittest.TestCase):
    def setUp(self):
        self.benchmark = self.enterContext(patch.object(dataset, "benchmark"))
        self.enterContext(patch.dict(os.environ, {"SPOT_VIDEOS": ""}))

    def test_launcher_preserves_project_defaults_from_another_directory(self):
        launcher = runpy.run_path(str(PROJECT / "examples/run_dataset.py"))
        with tempfile.TemporaryDirectory() as other, chdir(other):
            launcher["main"]([])
        self.benchmark.assert_called_once_with(
            workspace=PROJECT / "runs/spot_benchmark",
            videos=PROJECT / "data",
            dataset="mvk",
            mode="smoke",
            name="v1",
            frames=6,
            patterns=("*.mp4",),
            group_size=50,
            batch_size=1,
            device="auto",
            model="yoloe-26x-seg.pt",
        )

    def test_dataset_defaults_and_environment(self):
        os.environ["SPOT_VIDEOS"] = "collection folder"
        cli.main(["dataset", "--dataset", "lhe"])
        options = self.benchmark.call_args.kwargs
        self.assertEqual(options["videos"], Path("collection folder"))
        self.assertEqual(options["frames"], 8)
        self.assertEqual(options["workspace"], Path.cwd() / "runs/spot_benchmark")

    def test_explicit_options_replace_defaults(self):
        os.environ["SPOT_VIDEOS"] = "ignored"
        cli.main(
            [
                "dataset",
                "--workspace",
                "experiment",
                "--videos",
                "my videos",
                "--dataset",
                "lhe",
                "--mode",
                "full",
                "--run-name",
                "v2",
                "--frames-per-video",
                "3",
                "--video-patterns",
                "*.mkv",
                "*.mov",
                "--videos-per-group",
                "10",
                "--batch-size",
                "4",
                "--device",
                "cuda",
                "--model",
                "custom.pt",
            ]
        )
        self.benchmark.assert_called_once_with(
            workspace=Path("experiment"),
            videos=Path("my videos"),
            dataset="lhe",
            mode="full",
            name="v2",
            frames=3,
            patterns=("*.mkv", "*.mov"),
            group_size=10,
            batch_size=4,
            device="cuda",
            model="custom.pt",
        )

    def test_help_and_invalid_arguments_never_start_inference(self):
        with redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit) as help_exit:
            cli.main(["dataset", "--help"])
        self.assertEqual(help_exit.exception.code, 0)
        self.assertIn("--frames-per-video", output.getvalue())
        for flag, value in [
            ("--mode", "all"),
            ("--device", "gpu"),
            ("--batch-size", "0"),
            ("--frames-per-video", "-1"),
            ("--videos-per-group", "0"),
        ]:
            with (
                self.subTest(flag=flag),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.main(["dataset", flag, value])
            self.assertEqual(error.exception.code, 2)
        self.benchmark.assert_not_called()
