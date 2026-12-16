"""Prepare boxed frames and matched crops in PyCharm. Review the proposed objects before inference."""

import argparse
import re
import sys
from pathlib import Path

from cscience.features.benchmark.cli import saved_workspace
from cscience.features.benchmark.context_prompts import context_folder

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT / "runs" / "spot_benchmark"
DATASETS = ("lhe", "mvk")
MODE = "full"
RUN_NAME = "v1"
EXAMPLES_PER_CLASS = 3
PROPOSALS = ("text", "supplied")
PLAN_ONLY = False  # True writes the editable selection without opening any videos.
VIDEOS = None  # Use each saved plan. Override with a Path for a single dataset.


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument(
        "--workspace",
        type=Path,
        default=argparse.SUPPRESS,
        help=f"Folder containing results/ and templates/ (default: {WORKSPACE})",
    )
    p.add_argument("--datasets", nargs="+", default=DATASETS, help="Saved dataset prefixes")
    p.add_argument("--mode", choices=("full", "smoke"), default=MODE, help="Saved dataset mode")
    p.add_argument("--run-name", dest="name", default=RUN_NAME, help="Saved experiment name")
    p.add_argument("--examples-per-class", type=int, default=EXAMPLES_PER_CLASS, help="Maximum per label")
    p.add_argument(
        "--proposals",
        nargs="+",
        choices=("text", "supplied"),
        default=PROPOSALS,
        help="Saved detectors used for initial proposals",
    )
    p.add_argument("--plan-only", action="store_true", default=PLAN_ONLY, help="Skip video decoding")
    p.add_argument("--videos", type=Path, default=VIDEOS, help="Video root override for one dataset")
    args = p.parse_args(argv)
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in (*args.datasets, args.name)):
        p.error("Use simple dataset and run names")
    if args.videos and len(args.datasets) > 1:
        p.error("Use --videos with a single dataset")
    if args.examples_per_class < 1:
        p.error("Choose at least one example per class")
    workspace = saved_workspace(p, args, PROJECT, WORKSPACE)
    failures = 0
    for dataset in args.datasets:
        experiment = workspace / "results" / f"{dataset}-{args.mode}-{args.name}"
        try:
            path = context_folder(
                workspace,
                experiment,
                dataset,
                count=args.examples_per_class,
                variants=args.proposals,
                videos=args.videos,
                plan_only=args.plan_only,
            )
            print(dataset, path if args.plan_only else path / "review.html")
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(f"Skipped {dataset}   {exc}", file=sys.stderr)
            failures += 1
    if failures:
        raise SystemExit(f"Prompt preparation failed for {failures} dataset(s).")


if __name__ == "__main__":
    main()
