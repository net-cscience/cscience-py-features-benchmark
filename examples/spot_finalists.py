"""Export a single-vector SPOT profile or evaluate frozen rules once after independent annotation."""

import argparse
import shutil
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

from cscience.features.benchmark.dataset import DEFAULT_MODEL, read, save
from cscience.features.benchmark.optimization.evaluation import CONTROLS, FIXED, evaluate
from cscience.features.benchmark.optimization.inputs import (
    SCENARIOS,
    SEED,
    TRIALS,
    Gallery,
    archive_labels,
    digest,
    predictions,
    verify_selection,
)
from cscience.features.benchmark.optimization.pipeline import measured
from cscience.features.benchmark.optimization.reports import coverage, report
from cscience.features.benchmark.optimization.review import freeze, reviewed_queries
from cscience.features.benchmark.placements import Setting
from cscience.features.benchmark.samples import sha256


def profile(gallery, quality, gpu, model):
    """Resolve the archive that actually produced the selected predictions."""
    dataset = gallery.dataset
    item = read(quality / "candidate.json")
    split = read(quality / "split.json")
    if (
        item["inputs"] != gallery.inputs
        or item["split"] != digest(split)
        or split["inputs"] != gallery.inputs
    ):
        raise ValueError("Inputs changed since selection")
    if sha256(model) != gallery.plan["model_sha256"]:
        raise ValueError("Changed checkpoint")
    best = item["candidate"]
    name = best["variant"]
    selected = read(quality / "finalists.json")[name]
    path = Path(selected["path"])
    if any(sha256(path / key) != value for key, value in selected["hashes"].items()):
        raise ValueError("Selected prediction cache has changed")
    if selected["fresh"]:
        cfg = read(gpu / "config.json")
        if cfg["split"] != digest(split) or path != gpu / name / "full":
            raise ValueError("Different screen or source split")
        prompt = cfg["configs"][name]
        if prompt["mapping"]:
            raise ValueError("Internal prototype IDs require a canonicalizing connector")
        archive, checksum = gpu / name / f"{name}.npz", prompt["sha256"]
        sid = cfg["selection"]
        floor = prompt["options"]["confidence"]
    else:
        _, actual, sid = next(row for row in gallery.variants() if row[0] == name)
        if actual != path or not sid:
            raise ValueError("A verified contextual or matched-crop source is required")
        archive = path.parents[1] / "templates" / f"{dataset}.npz"
        checksum = read(path / "summary.json")["file_sha256"]["templates"]
        floor = 0.05
    refs = verify_selection(gallery, sid)
    if any(split["sources"][sha]["role"] != "reference" for sha in refs):
        raise ValueError("Reference group leakage")
    labels = archive_labels(archive, checksum)
    if labels != gallery.labels or len(labels) != 6:
        raise ValueError("Expected six canonical labels in text order")
    return best, split, archive, checksum, floor


def export(gallery, out, model, archive, checksum, floor):
    out.mkdir(parents=True, exist_ok=True)
    name = gallery.dataset
    dest = out / f"{name}.npz"
    if not dest.exists():
        with archive.open("rb") as src, dest.open("xb") as target:
            shutil.copyfileobj(src, target)
    if sha256(dest) != checksum:
        raise ValueError("Archive changed. Select a new export directory.")
    # This manifest is for the UI catalogue. Re-encoding it would discard the context blend.
    manifest = read(gallery.workspace / "templates" / f"templates-{name}-text.json")
    if list(manifest["text"]) != gallery.labels:
        raise ValueError("UI labels differ from archive")
    freeze(out / f"templates-{name}.json", manifest)
    settings = {
        "TemplateFolder": str(out),
        "TemplateName": name,
        "Checkpoint": str(model),
        "EmbeddingMode": "use-embedding",
        "Confidence": floor,
        "Lossless": True,
    }
    freeze(out / "profile.json", settings)
    freeze(
        out / "receipt.json",
        {
            "archive": checksum,
            "catalogue": digest(manifest),
            "profile": digest(settings),
            "model": sha256(model),
            "purpose": "Private development only. Use the prepared archive. Never rebuild from the UI catalogue.",
        },
    )


def final(gallery, quality, targets, best, split, floor):
    queries = reviewed_queries(read(targets), gallery, split)
    selected = read(quality / "finalists.json")
    candidate = best["variant"]
    # Text has no reference images of unknown origin. Include the opt-in runtime rule alongside the winner.
    setting = Setting(**best["setting"])
    if setting.penalty:
        setting = replace(setting, penalty=tuple(setting.penalty))
    choices = [("text", "spot", CONTROLS["spot"]), (candidate, "selected", setting)]
    runtime = replace(FIXED, sigma=0.10, confidence=floor)
    if runtime != choices[-1][2]:
        choices.append((candidate, "runtime", runtime))
    out = quality / "final"
    out.mkdir(exist_ok=True)
    plans = []
    for variant, key, setting in choices:
        item = selected[variant]
        if any(sha256(Path(item["path"]) / k) != v for k, v in item["hashes"].items()):
            raise ValueError("Finalist predictions changed")
        values = asdict(setting)
        if setting.penalty:
            values["penalty"] = list(setting.penalty)
        plans.append({"variant": variant, "rule": key, "setting": values, "inputs": item})
    freeze(
        out / "plan.json",
        {
            "plans": plans,
            "queries": queries,
            "split": digest(split),
            "seed": SEED,
            "trials": TRIALS,
            "scenarios": list(map(list, SCENARIOS)),
            "metrics": ["hit_at_5", "mrr", "hit_at_1", "miss_rate"],
        },
    )
    complete = out / "complete.json"
    if complete.exists():
        for key, value in read(complete).items():
            if sha256(out / key) != value:
                raise ValueError("Changed final report")
        return
    held = replace(gallery, queries=queries)
    tables = defaultdict(list)
    for variant in dict.fromkeys(row[0] for row in choices):
        item = selected[variant]
        path = Path(item["path"])
        if item["fresh"]:
            frames, hashes, stats = measured(path, held, tables, variant)
        else:
            frames, hashes, stats, counts, large = predictions(gallery, variant, path, item["selection"])
            stats["eligible_targets"] = coverage(held, variant, frames, counts, large, tables)
        rules = {k: s for v, k, s in choices if v == variant}
        evaluate(held, variant, frames, hashes, [], out, split, tables, stats, controls=rules, tune=False)
    # Use the same text baseline for all paired rows.
    from cscience.features.benchmark.optimization.evaluation import paired_interval

    reference = [r for r in tables["per_query"] if r["variant"] == "text"]
    for v, k, _ in choices[1:]:
        results = [r for r in tables["per_query"] if (r["variant"], r["rule"]) == (v, k)]
        for metric in ("noisy_hit_at_5", "noisy_mrr", "noisy_hit_at_1", "exact_mrr"):
            changes = [r[metric] - b[metric] for r, b in zip(results, reference, strict=True)]
            lo, hi = paired_interval(changes, [r["group"] for r in reference])
            tables["paired"].append(
                {
                    "variant": v,
                    "rule": k,
                    "baseline": "text/spot",
                    "metric": metric,
                    "groups": len({r["group"] for r in reference}),
                    "delta": sum(changes) / len(changes),
                    "low95": lo,
                    "high95": hi,
                }
            )
    report(
        out,
        held,
        tables,
        ["Independent labels. Frozen once. The reference is text with overlap scoring."],
        stage="independent test",
    )
    save(complete, {p.name: sha256(p) for p in out.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "gpu", "quality"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dataset", choices=["lhe", "mvk"], required=True)
    parser.add_argument("--model", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", type=Path)
    action.add_argument(
        "--reviewed-targets",
        type=Path,
        help="After checking case or session identities and completing human review",
    )
    args = parser.parse_args()
    g = Gallery.open(args.workspace.resolve(), args.dataset, "full-v1")
    model = (args.model or g.workspace / DEFAULT_MODEL).resolve()
    quality = args.quality.resolve() / args.dataset
    best, split, archive, checksum, floor = profile(
        g, quality, args.gpu.resolve() / args.dataset / "screen", model
    )
    if args.export:
        export(g, args.export.resolve() / args.dataset, model, archive, checksum, floor)
    else:
        final(g, quality, args.reviewed_targets, best, split, floor)


if __name__ == "__main__":
    main()
