"""Open in PyCharm and press Run to replay saved YOLOE predictions on the CPU."""

import argparse
import math
import re
import subprocess
import sys
from pathlib import Path

from cscience.features.benchmark.cli import saved_workspace
from cscience.features.benchmark.study import comparison, study

# Edit these defaults in PyCharm. CLI arguments override individual values.
PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT / "runs" / "spot_benchmark"
DATASETS = ("lhe", "mvk")
VARIANTS = ("supplied", "text")
# Optional fresh inference. (25, 50, 75, 100) adds four runs from an image-only cache.
VISUAL_PERCENT = ()
PROMPT_SOURCES = ("visual",)  # Use ("matched-crop", "context") after prepare_context_prompts.py.
MODEL = None  # Use the saved model, or set Path(r"D:\models\yoloe-26x-seg.pt") for a local copy.
MODE = "full"
RUN_NAME = "v1"
WORKERS = 2  # Independent CPU processes. Set to 1 to reduce memory use.
TRIALS = 100
SEED = 20261215

# Sweep each scoring setting against the same placements. No extraction or model downloads.
POSITION_SIGMAS = (0.03, 0.05, 0.065, 0.08, 0.10, 0.15)
CONFIDENCE_POWERS = (0, 0.25, 0.5, 0.75, 1)
MIN_CONFIDENCES = (0.05, 0.10, 0.15, 0.25)
AREA_PENALTIES = (None, (0.45, 0.60), (0.60, 0.95), (0.80, 0.98))
# (centre shift per frame axis, relative size error per box axis). Exact is always included.
ERRORS = ((0.025, 0), (0.05, 0), (0, 0.20), (0.05, 0.20), (0.10, 0.20))


def pair(value):
    try:
        a, b = value.split(":")
        return float(a), float(b)
    except ValueError:
        raise argparse.ArgumentTypeError("Expected two numbers, e.g. 0.05:0.20") from None


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument(
        "--workspace",
        type=Path,
        default=argparse.SUPPRESS,
        help=f"Folder containing results/ (default: {WORKSPACE})",
    )
    p.add_argument("--datasets", nargs="+", default=DATASETS, help="Saved dataset prefixes")
    p.add_argument("--variants", nargs="+", default=VARIANTS, help="Run suffixes")
    p.add_argument(
        "--model",
        type=Path,
        default=MODEL,
        help="Local weights for fresh visual runs, absolute or relative to the workspace",
    )
    p.add_argument(
        "--visual-percent",
        nargs="+",
        type=int,
        default=VISUAL_PERCENT,
        help="Opt in to new inference for each image share in (0,100]. The text run is 0%%.",
    )
    p.add_argument(
        "--prompt-sources",
        nargs="+",
        choices=("visual", "matched-crop", "context"),
        default=PROMPT_SOURCES,
        help="Visual template sets to run at each requested percentage",
    )
    p.add_argument("--mode", choices=("full", "smoke"), default=MODE, help="Saved dataset mode")
    p.add_argument("--run-name", dest="name", default=RUN_NAME, help="Saved experiment name")
    p.add_argument("--workers", type=int, default=WORKERS, help="Concurrent queries")
    p.add_argument("--trials", type=int, default=TRIALS, help="Trials per noisy placement")
    p.add_argument("--seed", type=int, default=SEED, help="Paired random seed")
    p.add_argument("--sigmas", nargs="+", type=float, default=POSITION_SIGMAS, help="Position tolerances")
    p.add_argument("--powers", nargs="+", type=float, default=CONFIDENCE_POWERS, help="Confidence exponents")
    p.add_argument("--thresholds", nargs="+", type=float, default=MIN_CONFIDENCES, help="Confidence floors")
    p.add_argument(
        "--penalties",
        nargs="+",
        type=lambda s: None if s == "none" else pair(s),
        default=AREA_PENALTIES,
        help="none or area START:END",
    )
    p.add_argument("--errors", nargs="+", type=pair, default=ERRORS, help="Position:size error bounds")
    args = p.parse_args(argv)
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in (*args.datasets, *args.variants, args.name)):
        p.error("Use simple dataset, variant and run names")
    if not all(0 < x <= 100 for x in args.visual_percent):
        p.error("Use visual percentages in (0, 100]")
    if set(args.prompt_sources) != {"visual"} and not args.visual_percent:
        p.error("Set --visual-percent to run the requested prompt sources")
    if args.trials < 1 or args.workers < 1 or args.seed < 0:
        p.error("Use at least one trial and worker, and a non-negative seed")
    if (
        not all(0 < s <= 1 for s in args.sigmas)
        or not all(0 <= x and math.isfinite(x) for x in args.powers)
        or not all(0 <= x <= 1 for x in args.thresholds)
    ):
        p.error("Check sigmas (0,1], powers ≥ 0 and thresholds [0,1]")
    if not all(t is None or 0 <= t[0] < t[1] <= 1 for t in args.penalties):
        p.error("Use none or area bounds 0 <= start < end <= 1")
    if not all(0 <= s <= 1 and 0 <= z < 1 and (s or z) for s, z in args.errors):
        p.error("Use nonzero error pairs with position in [0,1] and size in [0,1)")
    for key in (
        "datasets",
        "variants",
        "visual_percent",
        "prompt_sources",
        "sigmas",
        "powers",
        "thresholds",
        "penalties",
        "errors",
    ):
        setattr(args, key, tuple(dict.fromkeys(getattr(args, key))))
    args.workspace = saved_workspace(p, args, PROJECT, WORKSPACE)
    return args


def main(argv=None):
    opts = vars(parse_args(argv))
    datasets, variants = opts.pop("datasets"), opts.pop("variants")
    sources, percentages = opts.pop("prompt_sources"), opts.pop("visual_percent")
    runs = [(v, None, "visual") for v in variants]
    runs.extend((f"{s}-{v}", v, s) for s in sources for v in percentages)
    opts["scenarios"] = ((0.0, 0.0), *opts.pop("errors"))
    failures, completed = [], []
    for dataset in datasets:
        for variant, percent, source in runs:
            try:
                completed.append(
                    study(
                        dataset=dataset, variant=variant, visual_percent=percent, prompt_source=source, **opts
                    )
                )
            except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
                failures.append(f"{dataset}/{variant}   {exc}")
                print(f"Skipped {failures[-1]}", file=sys.stderr, flush=True)
    if completed:
        comparison(opts["workspace"], completed)
    if failures:
        raise SystemExit(f"Study incomplete. {len(failures)} run(s) failed. {len(completed)} completed.")


if __name__ == "__main__":
    main()
