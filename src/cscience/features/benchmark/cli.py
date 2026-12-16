"""Command line interface for manifest creation, inference and evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

from . import dataset
from .connectors import FEATURES, installed
from .runner import run
from .samples import sample


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def saved_workspace(parser, args, project, default):
    """Resolve a single existing workspace for both prompt preparation and study replay."""
    if hasattr(args, "workspace"):
        return args.workspace.expanduser().resolve()
    runs = project / "runs"
    root = default.expanduser().resolve()
    experiments = [f"{d}-{args.mode}-{args.name}" for d in args.datasets]
    # Preserve edited PyCharm defaults, partial runs and older plan-free prediction replays.
    if root != (runs / "spot_benchmark").resolve() or any(
        (root / "results" / name).is_dir() for name in experiments
    ):
        return root

    # Windows extraction can add a wrapper directory around the archived workspace.
    folders = [runs, *runs.glob("spot_benchmark*"), *runs.glob("spot_benchmark*/spot_benchmark*")]
    matches = {
        folder.resolve()
        for folder in folders
        if all((folder / "results" / name / "plan.json").is_file() for name in experiments)
    }
    if len(matches) > 1:
        choices = "\n".join(f'  --workspace "{path}"' for path in sorted(matches))
        parser.error(f"Multiple saved workspaces match. Choose one with\n{choices}")
    if matches:
        root = matches.pop()
        print(f"Using saved benchmark workspace {root}", flush=True)
    return root


def add_dataset_arguments(
    parser: argparse.ArgumentParser,
    project: Path,
    *,
    frames_per_video: int | None = None,
    video_patterns: tuple[str, ...] = ("*.mp4",),
):
    """Share options between the installed command and the PyCharm launcher."""
    parser.formatter_class = argparse.ArgumentDefaultsHelpFormatter
    parser.add_argument(
        "--workspace",
        type=Path,
        default=project / "runs" / "spot_benchmark",
        help="Directory containing templates, references and results",
    )
    parser.add_argument(
        "--videos",
        type=Path,
        default=Path(os.environ.get("SPOT_VIDEOS") or project / "data"),
        help="Video directory, overriding SPOT_VIDEOS",
    )
    parser.add_argument("--dataset", default="mvk", help="Template and reference prefix, e.g. mvk or lhe")
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
        help="Sample up to two distinct videos or the full collection",
    )
    parser.add_argument(
        "--run-name",
        dest="name",
        default="v1",
        help="Keep the name to resume or change it to start a new experiment",
    )
    parser.add_argument(
        "--frames-per-video",
        "--per-video",
        dest="frames",
        type=positive_int,
        default=argparse.SUPPRESS if frames_per_video is None else frames_per_video,
        help="Frames per video (default: 8 for lhe, 6 otherwise)"
        if frames_per_video is None
        else "Frames per video",
    )
    # argparse's extend action would append explicit globs to a nonempty default.
    parser.set_defaults(default_patterns=video_patterns)
    parser.add_argument(
        "--video-patterns",
        "--glob",
        dest="patterns",
        action="extend",
        nargs="+",
        metavar="GLOB",
        default=argparse.SUPPRESS,
        help=f"One or more quoted recursive globs (default: {' '.join(video_patterns)})",
    )
    parser.add_argument(
        "--videos-per-group", dest="group_size", type=positive_int, default=50, help="Videos per checkpoint"
    )
    parser.add_argument("--batch-size", type=positive_int, default=1, help="Frames per inference batch")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Automatically select a device or require CUDA or CPU",
    )
    parser.add_argument(
        "--model", default=dataset.DEFAULT_MODEL, help="Model path, absolute or relative to --workspace"
    )


def run_dataset(parser: argparse.ArgumentParser, *, default_patterns: tuple[str, ...], **options):
    """Resolve defaults that depend on the selected collection after parsing."""
    options.setdefault("frames", 8 if options["dataset"] == "lhe" else 6)
    options["patterns"] = tuple(options.get("patterns", default_patterns))
    try:
        dataset.benchmark(**options)
    except subprocess.CalledProcessError as error:
        # The worker already printed its traceback to the same console.
        parser.exit(
            1,
            f"Dataset worker stopped (exit code {error.returncode}). See the error above. "
            "Rerun with the same settings to reuse completed groups.\n",
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cscience-bench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show supported connectors and installed distributions")
    collection = commands.add_parser("dataset", help="Compare YOLOE templates on a video collection")
    add_dataset_arguments(collection, Path.cwd())
    select = commands.add_parser("sample", help="Create a portable JSONL manifest")
    select.add_argument("root", type=Path)
    select.add_argument("--out", type=Path, required=True)
    select.add_argument("--kind", choices=["video", "image", "audio", "text"], default="video")
    select.add_argument("--glob", dest="pattern", help="Recursive source pattern, e.g. '*.mp4'")
    select.add_argument("--exclude", action="append", default=[])
    select.add_argument(
        "--per-video", dest="count", type=int, default=6, help="Samples per video or audio file"
    )
    select.add_argument("--seconds", type=float, default=10, help="Maximum duration of an audio window")
    execute = commands.add_parser("run", help="Benchmark an installed connector")
    execute.add_argument("feature", choices=FEATURES)
    execute.add_argument("manifest", type=Path)
    execute.add_argument("--root", type=Path, required=True)
    execute.add_argument("--out", type=Path, required=True)
    execute.add_argument("--config", type=Path, help="JSON feature overrides")
    execute.add_argument("--batch-size", type=int, default=4)
    execute.add_argument("--warmup", type=int, default=1, help="Unmeasured first-batch calls")
    execute.add_argument("--repeat", type=int, default=1, help="Measured passes through the manifest")
    execute.add_argument("--print-results", action="store_true", help="Also print each saved prediction")
    report = commands.add_parser("report", help="Compare run timings and summarize detector output")
    report.add_argument("runs", nargs="+", type=Path)
    report.add_argument("--out", type=Path, required=True, help="CSV file")
    evaluate = commands.add_parser("rank", help="Replay canvas queries over YOLOE predictions")
    evaluate.add_argument("runs", nargs="+", type=Path)
    evaluate.add_argument("--queries", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument(
        "--area-penalty",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        help="Replay the YOLOE linear area penalty on unpenalized predictions",
    )
    evaluate.add_argument(
        "--confidence", type=float, default=0.0, help="Additional filter on saved detections"
    )
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "list":
            for name, feature in FEATURES.items():
                print(
                    f"{name:18} {', '.join(feature.methods):16} {installed('cscience-feature-' + name) or '-'}"
                )
        elif command == "dataset":
            run_dataset(collection, **args)
        elif command == "sample":
            if args["pattern"] is None:
                args["pattern"] = {"video": "*.mp4", "image": "*.jpg", "audio": "*.wav", "text": "*.txt"}[
                    args["kind"]
                ]
            sample(**args)
        elif command == "run":
            run(**args)
        elif command == "report":
            from .report import compare

            compare(**args)
        else:
            if not installed("scipy"):
                raise ValueError("Install the rank or yoloe extra to evaluate queries")
            from .ranking import rank

            rank(**args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
