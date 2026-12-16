"""Run a paired, resumable parameter study on frozen YOLOE predictions."""

import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial

import numpy as np

from .dataset import read, save
from .placements import grid, normalized, placements, replay
from .ranking import validate
from .report import detector_stats
from .samples import sha256


def load_inputs(experiment, dataset, variant, run=None, *, extract=normalized):
    manifest = experiment / "manifests" / f"{dataset}.jsonl"
    queries_path = experiment / f"{dataset}-queries.json"
    run = run or experiment / "runs" / f"{dataset}-{variant}"
    predictions = run / "predictions.jsonl"
    for path in (manifest, queries_path, run / "summary.json", predictions):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Complete the dataset run before replaying it.")
    info = read(run / "summary.json")
    if info["feature"] != "yoloe" or info["manifest_sha256"] != sha256(manifest):
        raise ValueError(f"Expected YOLOE predictions for the same manifest in {run}")
    if (experiment / "plan.json").is_file():
        plan = read(experiment / "plan.json")
        if plan["dataset"] != dataset or plan["manifest_sha256"] != info["manifest_sha256"]:
            raise ValueError(f"Dataset or manifest differs from the plan in {experiment}")
        if variant in {"supplied", "text"}:
            template = dataset if variant == "supplied" else f"{dataset}-text"
            expected = {"model": plan["model_sha256"], "templates": plan["templates"][template]}
            if info["file_sha256"] != expected:
                raise ValueError(f"Model or templates differ from the plan in {run}")
    config = info["connector"]["configuration"]
    if config.get("area_penalty"):
        raise ValueError(f"Use predictions without an area penalty in {run}")
    queries = read(queries_path)
    if not queries or len({q["name"] for q in queries}) != len(queries):
        raise ValueError(f"Add uniquely named reference queries to {queries_path}")
    for q in queries:
        validate(q)
    wanted = {p["label"] for q in queries for p in q["pins"]}
    samples, frames = {}, {}
    with manifest.open(encoding="utf-8") as refs, predictions.open(encoding="utf-8") as rows:
        for ref, line in zip(refs, rows, strict=True):
            pred = json.loads(line)
            result = pred.pop("result")
            key = pred["id"]
            if json.loads(ref) != pred or key in samples:
                raise ValueError(f"Predictions differ from the manifest at {key} in {run}")
            samples[key] = pred["sha256"]
            found = extract(result, wanted)
            if found:
                frames[key] = found
    if len(samples) != info["samples"]:
        raise ValueError(f"Unexpected sample count in {run}")
    for q in queries:
        if q["target"] not in samples:
            raise ValueError(f"Unknown target {q['target']} in {queries_path}")
    inputs = {
        "manifest": info["manifest_sha256"],
        "predictions": sha256(predictions),
        "queries": sha256(queries_path),
        "summary": sha256(run / "summary.json"),
        "files": info.get("file_sha256", {}),
    }
    return queries, samples, frames, inputs, config["confidence"]


def coverage(queries, frames):
    """Count label-compatible detections on the target before spatial or confidence filtering."""
    for q in queries:
        needed = Counter(p["label"] for p in q["pins"])
        frame = frames.get(q["target"], {})
        found = {label: len(frame.get(label, [])) for label in needed}
        yield {
            "query": q["name"],
            "target": q["target"],
            "required": json.dumps(needed),
            "detected": json.dumps(found),
            "eligible": all(found[label] >= n for label, n in needed.items()),
        }


def metrics(ranks):
    """Pool paired trials with equal query weight. Missing targets remain in the denominator."""
    return {
        "hit_at_1": (ranks == 1).mean(axis=-1),
        "hit_at_5": ((ranks > 0) & (ranks <= 5)).mean(axis=-1),
        "mrr": (1 / np.where(ranks > 0, ranks, np.inf)).mean(axis=-1),
        "miss_rate": (ranks == 0).mean(axis=-1),
    }


def describe(setting):
    return {
        "rule": setting.rule,
        "position_sigma": setting.sigma,
        "confidence_power": setting.power,
        "aggregation": setting.aggregation,
        "min_confidence": setting.confidence,
        "area_start": setting.penalty[0] if setting.penalty else None,
        "area_end": setting.penalty[1] if setting.penalty else None,
    }


def write_table(path, rows):
    rows = iter(rows)
    first = next(rows)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    temp.replace(path)


def summarize(out, dataset, variant, queries, sources, settings, scenarios, trials, ranks):
    """Report each error condition separately. Select by mean noisy Hit@5, then MRR and exact MRR."""
    base = {"dataset": dataset, "variant": variant}
    columns = [dict(setting=i, **describe(s)) for i, s in enumerate(settings)]
    conditions, blocks = [], []
    start = 0
    for shift, scale in scenarios:
        n = 1 if shift == scale == 0 else trials
        conditions.append({"position_error": shift, "size_error": scale, "trials": n})
        blocks.append(metrics(ranks[:, :, start : start + n]))
        start += n
    write_table(
        out / "metrics.csv",
        (
            {
                **base,
                **column,
                **condition,
                "queries": len(queries),
                **{k: v[:, j].mean() for k, v in scores.items()},
            }
            for condition, scores in zip(conditions, blocks, strict=True)
            for j, column in enumerate(columns)
        ),
    )
    write_table(
        out / "per_query.csv",
        (
            {
                **base,
                "setting": j,
                **condition,
                "query": query["name"],
                "target": query["target"],
                "pins": len(query["pins"]),
                "original_rank": int(ranks[i, j, 0]) or None,
                **{k: v[i, j] for k, v in scores.items()},
            }
            for condition, scores in zip(conditions, blocks, strict=True)
            for j in range(len(settings))
            for i, query in enumerate(queries)
        ),
    )
    exact = blocks[0]
    noisy = {k: np.mean([block[k] for block in blocks[1:]], axis=0) for k in exact}

    def result(j, mask):
        return {
            **base,
            **columns[j],
            "queries": int(mask.sum()),
            **{"original_" + k: a[mask, j].mean() for k, a in exact.items()},
            **{"noisy_" + k: a[mask, j].mean() for k, a in noisy.items()},
        }

    def choose(mask):
        quality = (noisy["hit_at_5"], noisy["mrr"], exact["mrr"])
        # Use the grid order to break exact ties, just like the full leaderboard.
        return max(range(len(settings)), key=lambda j: tuple(a[mask, j].mean() for a in quality))

    all_rows = np.ones(len(queries), dtype=bool)
    board = [result(i, all_rows) for i in range(len(settings))]
    board.sort(key=lambda row: (row["noisy_hit_at_5"], row["noisy_mrr"], row["original_mrr"]), reverse=True)
    write_table(out / "leaderboard.csv", board)
    # Exclude all queries from the held-out source during selection. Retain the full search gallery.
    videos = np.array([sources[q["target"]] for q in queries])
    folds = []
    if len(set(videos)) > 1:
        for video in sorted(set(videos)):
            held_out = videos == video
            folds.append({"held_out_sha256": video, **result(choose(~held_out), held_out)})
        write_table(out / "held_out.csv", folds)
    return {
        **board[0],
        "target_videos": len(set(videos)),
        **{
            f"held_out_noisy_{key}": sum(f["queries"] * f[f"noisy_{key}"] for f in folds) / len(queries)
            if folds
            else None
            for key in noisy
        },
    }


def run_query(task, frames, settings):
    path, query, samples = task
    print(f"  {path.stem}   {query['name']}" + ("   [complete]" if path.exists() else ""), flush=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            ranks = data["ranks"]
    else:
        ranks = replay(frames, query, samples, settings)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, ranks=ranks)
        tmp.replace(path)
    if ranks.shape != (len(settings), len(samples)):
        raise ValueError(f"Invalid checkpoint {path}")
    return ranks


def study(
    workspace,
    dataset,
    variant,
    mode,
    name,
    sigmas,
    powers,
    thresholds,
    penalties,
    scenarios,
    trials,
    seed,
    workers=1,
    visual_percent=None,
    model=None,
    prompt_source="visual",
):
    experiment = workspace / "results" / f"{dataset}-{mode}-{name}"
    run = experiment / "runs" / f"{dataset}-{variant}"
    if visual_percent is not None:
        from .prompt_mix import mixed_run

        # Verify the base data and thresholds before launching a potentially long extraction.
        extraction_floor = load_inputs(experiment, dataset, "text")[-1]
        if min(thresholds) < extraction_floor:
            raise ValueError("Raise the confidence thresholds to the text extraction floor")
        run = mixed_run(workspace, experiment, dataset, visual_percent, model=model, source=prompt_source)
    questions, sources, frames, inputs, floor = load_inputs(experiment, dataset, variant, run)
    if visual_percent is not None and prompt_source in ("context", "matched-crop"):
        inputs["selection"] = read(run.parents[1] / "plan.json")["mix"]["selection"]
    near_full = detector_stats(run, len(sources))["samples_area_ge_90pct"]
    if min(thresholds) < floor:
        raise ValueError(f"{variant} predictions start at {floor}. Raise the study thresholds or re-extract.")
    multiple = any(len(q["pins"]) > 1 for q in questions)
    settings = grid(sigmas, powers, thresholds, penalties, multiple)
    plan = {
        "version": 1,
        "dataset": dataset,
        "variant": variant,
        "experiment": experiment.name,
        "inputs": inputs,
        "seed": seed,
        "trials": trials,
        "scenarios": scenarios,
        "settings": [asdict(s) for s in settings],
    }
    run_id = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
    out = workspace / "studies" / experiment.name / variant / run_id
    parts = out / "checkpoints"
    parts.mkdir(parents=True, exist_ok=True)
    save(out / "plan.json", plan)
    print(
        f"{dataset}/{variant}   {len(settings):,} settings × {len(questions)} queries × "
        f"{1 + trials * (len(scenarios) - 1)} placements.\n{out}",
        flush=True,
    )
    series = placements(questions, scenarios, trials, seed)
    tasks = [
        (parts / f"{i:04}.npz", q, np.concatenate(blocks))
        for i, (q, blocks) in enumerate(zip(questions, series, strict=True), 1)
    ]
    run = partial(run_query, frames=frames, settings=settings)
    parallel = min(workers, sum(not path.exists() for path, _, _ in tasks))
    if parallel > 1:
        with ProcessPoolExecutor(parallel) as pool:
            results = list(pool.map(run, tasks))
    else:
        results = list(map(run, tasks))
    counts = list(coverage(questions, frames))
    write_table(out / "coverage.csv", counts)
    best = summarize(
        out, dataset, variant, questions, sources, settings, scenarios, trials, np.stack(results)
    )
    print(
        f"Best in this sweep   setting {best['setting']}   mean noisy Hit@5 {best['noisy_hit_at_5']:.1%}"
        f"   MRR {best['noisy_mrr']:.3f}",
        flush=True,
    )
    return {
        "study": out.relative_to(workspace / "studies").as_posix(),
        "settings": len(settings),
        "samples": len(sources),
        "prompt_selection": inputs.get("selection", ""),
        "eligible_targets": sum(row["eligible"] for row in counts),
        "near_full_frame_rate": near_full / len(sources),
        **best,
    }


def comparison(workspace, completed):
    key = json.dumps([r["study"] for r in completed]).encode()
    path = workspace / "studies" / f"comparison-{hashlib.sha256(key).hexdigest()[:16]}.csv"
    write_table(path, completed)
    print(f"Comparison   {path}")
