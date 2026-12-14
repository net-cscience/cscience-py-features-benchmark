"""Command line interface for manifest creation, inference and evaluation."""

import argparse
from pathlib import Path

from .connectors import FEATURES, installed
from .runner import run
from .samples import sample


def main():
    parser = argparse.ArgumentParser(prog="cscience-bench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show supported connectors and installed distributions")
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
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        if command == "list":
            for name, feature in FEATURES.items():
                print(
                    f"{name:18} {', '.join(feature.methods):16} {installed('cscience-feature-' + name) or '-'}"
                )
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
