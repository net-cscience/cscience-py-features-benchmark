"""Replay frozen YOLOE studies, check local inference or screen new prompt variants."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from cscience.features.benchmark.dataset import DEFAULT_MODEL, read, save
from cscience.features.benchmark.optimization import extraction, pipeline
from cscience.features.benchmark.optimization.inputs import (
    SCENARIOS,
    SEED,
    TRIALS,
    Gallery,
    find_workspace,
    saved_studies,
    video_root,
)
from cscience.features.benchmark.optimization.reports import report
from cscience.features.benchmark.optimization.review import freeze, review
from cscience.features.benchmark.samples import sha256

# PyCharm defaults. Environment variables override these, and explicit flags take priority.
PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = None
LHE_VIDEOS = MVK_VIDEOS = MODEL = OUTPUT = None
DATASETS = ("lhe", "mvk")
MODE = "smoke"
DEVICE = "auto"
RESUME = False


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("workspace", WORKSPACE),
        ("lhe-videos", LHE_VIDEOS),
        ("mvk-videos", MVK_VIDEOS),
        ("model", MODEL),
        ("output", OUTPUT),
    ):
        parser.add_argument(
            "--" + name, type=Path, default=os.getenv("SPOT_" + name.replace("-", "_").upper()) or default
        )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--run", default="full-v1", help="Saved experiment suffix")
    parser.add_argument("--mode", choices=("smoke", "replay", "full"), default=MODE)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=DEVICE)
    parser.add_argument("--preflight", action="store_true", help="Read-only resource check")
    parser.add_argument("--resume", action="store_true", default=RESUME)
    parser.add_argument(
        "--shared-decode",
        type=int,
        metavar="WORKERS",
        help="Run the contextual CUDA screen with concurrent FFmpeg decoding in full mode",
    )
    parser.add_argument("--screen-only", action="store_true", help="Stop before promoting a new prompt")
    parser.add_argument("--groups", type=Path, help="Directory with reviewed <dataset>.json source maps")
    parser.add_argument("--selection", help="Select one saved prompt selection ID for a single collection")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--review", action="store_true", help="Decode an offline review queue, no inference")
    action.add_argument(
        "--final", action="store_true", help="Score frozen finalists once on reviewed targets"
    )
    a = parser.parse_args(argv)
    if a.shared_decode is not None and (
        a.mode != "full" or a.review or a.final or not 1 <= a.shared_decode <= 32
    ):
        parser.error("--shared-decode requires --mode full, 1 to 32 workers and no review or final")
    if a.screen_only and not a.shared_decode:
        parser.error("--screen-only requires --shared-decode")
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in (*a.datasets, a.run)):
        parser.error("Use simple dataset names and run suffixes")
    if a.selection and len(a.datasets) != 1:
        parser.error("Use --selection with a single dataset")
    project = Path(os.getenv("SPOT_BENCHMARK_ROOT") or PROJECT).expanduser().resolve()
    a.workspace = find_workspace(project, a.workspace, [f"{d}-{a.run}" for d in a.datasets])
    suffix = "screen" if a.shared_decode else a.mode
    a.output = (a.output or a.workspace / "optimization" / f"{a.run}-{suffix}").expanduser().resolve()
    return a


def weights(args, plan):
    if args.model:
        return (args.workspace / args.model.expanduser()).resolve()
    candidates = [
        args.workspace / DEFAULT_MODEL,
        args.workspace / plan.get("model", DEFAULT_MODEL),
        PROJECT.parent / ".cache" / "spot-models" / DEFAULT_MODEL,
        Path.home() / ".cache" / "spot-models" / DEFAULT_MODEL,
    ]
    return next((p.resolve() for p in candidates if p.is_file()), None)


@contextmanager
def writer(directory, resume):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and (directory / "STATUS.md").exists():
            raise ValueError("Output already exists. Pass --resume or choose a new --output.")
        yield


def process(args, dataset, log):
    gallery = Gallery.open(args.workspace, dataset, args.run)
    videos = video_root(getattr(args, dataset + "_videos", None), gallery.plan, args.workspace, dataset)
    model = weights(args, gallery.plan)
    if args.preflight:
        studies = saved_studies(gallery)
        variants = [v for v, p, _ in gallery.variants() if (p / "predictions.jsonl").exists()]
        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "samples": len(gallery.samples),
                    "queries": len(gallery.queries),
                    "manifest": gallery.inputs["manifest"],
                    "labels": gallery.labels,
                    "videos": str(videos),
                    "studies": sum(map(len, studies.values())),
                    "variants": variants,
                    "model": str(model),
                    "model_sha256": sha256(model) if model and model.exists() else None,
                },
                indent=2,
            )
        )
        if args.mode == "replay" and not (studies or variants):
            raise FileNotFoundError("No rank checkpoints or predictions")
        if args.mode != "replay" and not args.review and not args.final:
            if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
                raise FileNotFoundError("Install FFmpeg and ffprobe")
            if not (args.workspace / "templates" / f"{dataset}-text.npz").is_file():
                raise FileNotFoundError("Missing text template cache")
            if not videos or not videos.is_dir() or not model or not model.is_file():
                raise FileNotFoundError("Missing local video root or checkpoint")
            if sha256(model) != gallery.plan["model_sha256"]:
                raise ValueError("Checkpoint mismatch")
            sample = gallery.samples[gallery.queries[0]["target"]]
            path = (videos / sample["path"]).resolve()
            if not path.is_relative_to(videos) or sha256(path) != sample["sha256"]:
                raise ValueError("Missing or changed video")
        return
    directory = args.output / dataset
    if videos and (directory.is_relative_to(videos) or args.output.is_relative_to(videos)):
        raise ValueError("Output must be outside the video root")
    directory.mkdir(exist_ok=True)
    freeze(
        directory / "inputs.json", {"plan": gallery.plan, "inputs": gallery.inputs, "labels": gallery.labels}
    )
    log(f"{dataset} · verified {len(gallery.samples)} samples and {len(gallery.queries)} queries")
    if args.mode == "smoke" and not args.review and not args.final:
        device = extraction.device_for(args.device, False)
        summary = extraction.smoke(gallery, videos, model, device, directory / "smoke")
        save(directory / "smoke.json", summary)
        log(f"{dataset} · smoke passed on {device} · {summary['inference_s']:.3f} s inference")
        return
    meta = read(args.groups / f"{dataset}.json") if args.groups else None
    records, studies, split, selection = pipeline.catalog(gallery, directory, meta, args.selection)
    if split.get("missing_prompt_files"):
        log(f"{dataset} · source disjointness and pixels unverified. Missing {split['missing_prompt_files']}")
        if args.review or args.final:
            raise ValueError("Restore the original prompt snapshot before review or testing")
    log(f"{dataset} · froze {len(split['queue'])} detector-independent review frames")
    if args.final:
        pipeline.final(gallery, directory, split)
        log(f"{dataset} · frozen test complete")
        return
    if args.review:
        proposals = review(gallery, split, videos, directory)
        log(f"{dataset} · open {directory / 'review/index.html'}")
        if proposals:
            log(f"{dataset} · review machine proposals separately at {proposals}")
        return
    if (directory / "final/plan.json").exists():
        raise ValueError("Finalists are frozen. Resume only with --final.")
    if args.shared_decode:
        from cscience.features.benchmark.optimization import shared_decode

        if not meta or not videos or not model:
            raise ValueError("Prepare source groups and verify the model and videos first")
        extraction.device_for(args.device, True)
        shared_decode.run(
            gallery, split, videos, model, directory / "screen", args.shared_decode, not args.screen_only, log
        )
        return
    tables = defaultdict(list)
    notes = [
        f"Selection {selection or 'unavailable'}. "
        + (
            "Case or dive groups supplied."
            if meta
            else "Grouping is by video hash only. Verify related clips before test."
        )
    ]
    if not gallery.labels:
        notes.append("Prompt archives absent. Vocabulary and class order are unverified.")
    if split.get("missing_prompt_files"):
        notes.append("Incomplete prompt snapshot. Crop pixels and source disjointness remain unverified.")
    pipeline.run_cached(gallery, directory, records, studies, split, tables, notes, log)
    report(directory, gallery, tables, notes)
    pipeline.finalists(directory, records, tables)
    log(f"{dataset} · cached comparison saved to {directory / 'report.html'}")
    if args.mode == "full":
        if split.get("missing_prompt_files"):
            raise ValueError("Restore the original prompt snapshot before fresh screening")
        if not model or not model.is_file() or not videos or not videos.is_dir():
            raise FileNotFoundError("Fresh screen requires videos and model")
        if any(r["status"].startswith("mismatch") for r in tables["historical"]):
            raise ValueError("Investigate historical discrepancies before fresh screening")
        device = extraction.device_for(args.device, True)
        extraction.smoke(gallery, videos, model, device, directory / "smoke")
        pipeline.screen(gallery, directory, records, split, selection, videos, model, device, tables, log)
        for name in ("historical", "crosscheck", "paired"):
            tables.pop(name, None)
        report(directory, gallery, tables, notes)
        pipeline.finalists(directory, records, tables)
        log(f"{dataset} · screen and matched full gallery complete")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse(argv)
    start = perf_counter()
    failures = []

    def log(message):
        line = f"- {perf_counter() - start:.2f} s · {message}"
        print(line, flush=True)
        if not args.preflight:
            with (args.output / "STATUS.md").open("a", encoding="utf-8") as stream:
                print(line, file=stream)

    def run():
        for dataset in args.datasets:
            try:
                process(args, dataset, log)
            except (
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                subprocess.CalledProcessError,
                ImportError,
            ) as exc:
                log(f"{dataset} failed · {exc}")
                failures.append(dataset)

    if args.preflight:
        print(
            "Workspace", args.workspace, "FFmpeg", shutil.which("ffmpeg"), "ffprobe", shutil.which("ffprobe")
        )
        print("Free bytes", shutil.disk_usage(PROJECT).free, "nvidia-smi", shutil.which("nvidia-smi"))
        model = weights(args, {})
        if model and model.is_file():
            print("Checkpoint", model, sha256(model))
        print(json.dumps(extraction.runtime(), indent=2))
        run()
    else:
        if args.output == args.workspace or args.workspace.is_relative_to(args.output):
            raise ValueError("Use an output directory separate from the workspace root")
        for key in ("results", "studies", "templates", "prompts", "mixes", "references"):
            if args.output.is_relative_to(args.workspace / key):
                raise ValueError("Output must be separate from all saved inputs")
        for dataset in args.datasets:
            plan = args.workspace / "results" / f"{dataset}-{args.run}" / "plan.json"
            videos = video_root(
                getattr(args, dataset + "_videos", None),
                read(plan) if plan.is_file() else {},
                args.workspace,
                dataset,
            )
            if videos and args.output.is_relative_to(videos):
                raise ValueError("Output must be outside the video root")
        with writer(args.output, args.resume):
            config = {
                "workspace": str(args.workspace),
                "mode": args.mode,
                "run": args.run,
                "seed": SEED,
                "scenarios": list(map(list, SCENARIOS)),
                "trials": TRIALS,
            }
            freeze(args.output / "config.json", config)
            save(args.output / "runtime.json", dict(**extraction.runtime(), args=argv))
            again = subprocess.list2cmdline(
                [
                    sys.executable,
                    "-P",
                    str(Path(__file__).resolve()),
                    *argv,
                    *([] if "--resume" in argv else ["--resume"]),
                ]
            )
            log(f"Run configuration in config.json and runtime.json. Resume with `{again}`")
            run()
            log("Incomplete" if failures else "Requested stages complete")
    if failures:
        raise SystemExit(f"Unavailable or invalid inputs for {', '.join(failures)}")


if __name__ == "__main__":
    main()
