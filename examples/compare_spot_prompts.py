"""Compare promoted prompts against cached controls, with one scoring change per contrast."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from cscience.features.benchmark.dataset import read, save
from cscience.features.benchmark.optimization.evaluation import CONTROLS, FIXED, evaluate, scores
from cscience.features.benchmark.optimization.inputs import (
    SCENARIOS,
    SEED,
    TRIALS,
    Gallery,
    digest,
    predictions,
)
from cscience.features.benchmark.optimization.pipeline import measured
from cscience.features.benchmark.optimization.reports import coverage, quality, report
from cscience.features.benchmark.optimization.review import freeze
from cscience.features.benchmark.placements import placements, replay
from cscience.features.benchmark.samples import sha256
from cscience.features.benchmark.study import write_table


def controls(low=False):
    rules = {
        **CONTROLS,
        "soft-125": replace(FIXED, power=0.125),
        "sqrt": replace(FIXED, power=0.5),
        "power-75": replace(FIXED, power=0.75),
        "narrow": replace(FIXED, sigma=0.05),
        "wide": replace(FIXED, sigma=0.10),
        "wide-geometric": replace(FIXED, sigma=0.10, aggregation="geometric"),
        "wide-linear": replace(FIXED, sigma=0.10, power=1),
        "wide-strict": replace(FIXED, sigma=0.10, rule="size_strict"),
        "large-penalty": replace(FIXED, penalty=(0.8, 0.98)),
    }
    if low:
        rules.update(
            {
                f"low-{k}": replace(v, confidence=0.01)
                for k, v in list(rules.items())
                if k in ("fixed", "linear-confidence", "sqrt", "spot", "wide", "strict-size")
            }
        )
    return rules


def board(gallery, variant, frames, out, minimum):
    """Replay the same noisy pins clamped like the board when moved, as a sensitivity check."""
    results = []
    names = ["spot", "fixed", "geometric", "wide", "wide-geometric"]
    if variant.endswith("-low"):
        names = ["low-spot", "low-fixed", "low-wide"]
    settings = [controls(True)[name] for name in names]
    for q, blocks in zip(gallery.queries, placements(gallery.queries, SCENARIOS, TRIALS, SEED), strict=True):
        pins = np.concatenate(blocks)
        pins[:, :, 2:] = np.maximum(pins[:, :, 2:], minimum)
        half = pins[:, :, 2:] / 2
        pins[:, :, :2] = np.clip(pins[:, :, :2], half, 1 - half)
        ranks = replay(frames, q, pins, settings)
        results.append(ranks)
    for name, ranks in zip(names, np.stack(results, axis=1), strict=True):
        out.append(
            dict(
                variant=variant,
                rule=name,
                min_width=minimum[0],
                min_height=minimum[1],
                **{k: v.mean() for k, v in scores(ranks).items()},
            )
        )


def analyze(workspace, gpu, dataset, out, board_check):
    gallery = Gallery.open(workspace, dataset, "full-v1")
    root = gpu / dataset / "screen"
    split = read(root / "split.json")
    if split["inputs"] != gallery.inputs:
        raise ValueError("Gallery or queries changed")
    out.mkdir(exist_ok=True, parents=True)
    if (out / "final" / "plan.json").exists():
        raise ValueError("Finalists already frozen")
    freeze(out / "split.json", split)
    tables = defaultdict(list)
    clamped = []
    latencies = []
    paths = {}
    cached = {name: (p, sid) for name, p, sid in gallery.variants()}
    promoted = read(root / "promote.json")
    for name in ["supplied", "text", "matched-crop-25", "context-25", "context-50", *promoted]:
        fresh = name in promoted
        if fresh:
            path = root / name / "full"
            if any(sha256(path / k) != v for k, v in read(path / "receipt.json").items()):
                raise ValueError("Prediction checksum mismatch")
            frames, hashes, stats = measured(path, gallery, tables, name)
            sid = ""
        else:
            path, sid = cached[name]
            frames, hashes, stats, counts, large = predictions(gallery, name, path, sid)
            stats["eligible_targets"] = coverage(gallery, name, frames, counts, large, tables)
        paths[name] = {
            "path": str(path),
            "selection": sid,
            "fresh": fresh,
            "hashes": {k: sha256(path / k) for k in ("predictions.jsonl", "summary.json")},
        }
        rules = controls(name.endswith("-low"))
        evaluate(gallery, name, frames, hashes, [], out, split, tables, stats, controls=rules, tune=False)
        if board_check:
            for minimum in ((0.10, 0.12), (0.035, 0.035)):
                board(gallery, name, frames, clamped, minimum)
        for key in ("spot", "fixed", "geometric", "wide", "wide-geometric"):
            times = []
            for q, blocks in zip(
                gallery.queries, placements(gallery.queries, SCENARIOS, TRIALS, SEED), strict=True
            ):
                start = perf_counter()
                replay(frames, q, blocks[0], [rules[key]])
                times.append((perf_counter() - start) * 1000)
            latencies.append(
                {
                    "variant": name,
                    "rule": key,
                    "n": len(times),
                    "mean_ms": np.mean(times),
                    "median_ms": np.median(times),
                    "p95_ms": np.percentile(times, 95),
                }
            )
        print(dataset, name, stats["eligible_targets"], "eligible", flush=True)
    report(
        out,
        gallery,
        tables,
        [
            "Fixed full-gallery rules. Fold selection and historical checks are in the original grouped replay.",
            "Low indicates a fresh extraction at 0.01. Only low-prefixed rules admit detections below 0.05.",
            "Screen models shared a CUDA process. Decode seconds sum concurrent FFmpeg tasks.",
            "One site-period group cannot yield a grouped interval.",
        ],
        stage="development comparison",
    )
    write_table(out / "latency.csv", latencies)
    if clamped:
        write_table(out / "board.csv", clamped)
    best = max(tables["comparison"], key=quality)
    candidate = {
        "variant": best["variant"],
        "rule": best["rule"],
        "setting": asdict(controls(True)[best["rule"]]),
    }
    save(
        out / "candidate.json",
        {
            "stage": "development",
            "recommend_default": False,
            "candidate": candidate,
            "inputs": gallery.inputs,
            "split": digest(split),
            "seed": SEED,
            "trials": TRIALS,
            "scenarios": SCENARIOS,
        },
    )
    save(out / "finalists.json", paths)
    print(candidate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=["lhe", "mvk"], default=["lhe", "mvk"])
    parser.add_argument("--board-check", action="store_true")
    args = parser.parse_args()
    for dataset in args.datasets:
        analyze(
            args.workspace.resolve(),
            args.gpu.resolve(),
            dataset,
            args.output.resolve() / dataset,
            args.board_check,
        )
