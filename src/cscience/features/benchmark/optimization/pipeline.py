"""Keep development, screened galleries and reviewed final targets separate."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace

from ..dataset import read, save
from ..placements import normalized
from ..samples import sha256
from .evaluation import CONTROLS, FIXED, evaluate
from .extraction import extract, runtime
from .inputs import SCENARIOS, SEED, TRIALS, digest, predictions, rows, saved_studies
from .prototypes import blend, encode
from .reports import candidate, coverage, quality, report
from .review import export, freeze, prepare_split, reviewed_queries


def catalog(gallery, directory, metadata, selection):
    studies = saved_studies(gallery)
    records = {}
    for variant, path, sid in gallery.variants():
        if selection and sid and selection != sid:
            continue
        if (variant, sid) in records:
            raise ValueError(f"Multiple prediction sets for {variant} and selection {sid}")
        if (path / "predictions.jsonl").exists():
            records[variant, sid] = path
    for key in studies:
        if not selection or not key[1] or key[1] == selection:
            records.setdefault(key, None)
    selections = {sid for _, sid in records if sid}
    if selection:
        selections.add(selection)
    if len(selections) > 1:
        raise ValueError(f"Choose one --selection from {sorted(selections)} per dataset")
    if not selections:
        current = gallery.workspace / "prompts" / gallery.experiment.name / "selection.json"
        if current.is_file() and (current.parent / sha256(current)[:16]).is_dir():
            selections.add(sha256(current)[:16])
    split = prepare_split(gallery, directory, selections, metadata)
    return records, studies, split, next(iter(selections), None)


def run_cached(gallery, directory, records, studies, split, tables, notes, log):
    if not records:
        raise FileNotFoundError(f"No merged runs or compatible studies for {gallery.experiment.name}")
    for (variant, sid), path in records.items():
        log(f"{gallery.dataset} · {variant} · validating inputs")
        stats = {
            "decode_s": None,
            "inference_s": None,
            "postprocess_s": None,
            "peak_cuda_bytes": None,
            "index_bytes": None,
            "large_frames": None,
            "eligible_targets": None,
        }
        frames = hashes = None
        if path:
            frames, hashes, stats, counts, large = predictions(gallery, variant, path, sid)
            stats["eligible_targets"] = coverage(gallery, variant, frames, counts, large, tables)
        else:
            notes.append(
                f"{variant} has ranks only. Extraction settings, detections and timing are unverified."
            )
        used = evaluate(
            gallery, variant, frames, hashes, studies.get((variant, sid), []), directory, split, tables, stats
        )
        log(f"{gallery.dataset} · {variant} · completed {used.name if used else 'CPU ranking'}")


def measured(folder, gallery, tables, variant):
    frames, counts, large = {}, Counter(), Counter()
    near_full = 0
    for sample, prediction in zip(gallery.samples.values(), rows(folder / "predictions.jsonl"), strict=True):
        result = prediction.pop("result")
        if prediction != sample:
            raise ValueError("Gallery mismatch")
        found = normalized(result, gallery.labels)
        if found:
            frames[sample["id"]] = found
        counts.update(found.keys())
        big = {
            label
            for label, boxes in found.items()
            if any((r - l) * (b - t) >= 0.9 for l, t, r, b, _ in boxes)
        }
        large.update(big)
        near_full += bool(big)
    summary = read(folder / "summary.json")
    stats = {k: summary.get(k) for k in ("decode_s", "inference_s", "postprocess_s", "peak_cuda_bytes")}
    stats.update(
        index_bytes=(folder / "predictions.jsonl").stat().st_size,
        large_frames=near_full,
        eligible_targets=coverage(gallery, variant, frames, counts, large, tables),
    )
    return frames, read(folder / "receipt.json"), stats


def screen(gallery, directory, records, split, selection, videos, model, device, tables, log):
    """Compare one change at a time. Promote only the best new screen and any missing controls."""
    reviewed = directory / "reviewed.json"
    pools = {}
    if selection:
        pools["original"] = gallery.workspace / "prompts" / gallery.experiment.name / selection
    if reviewed.is_file():
        data = read(reviewed)
        if data["manifest_sha256"] != gallery.inputs["manifest"] or any(
            len(v) != 3 for v in data["classes"].values()
        ):
            raise ValueError("Review three independent examples per class from this gallery")
        pool = directory / "balanced" / digest(data)[:16]
        export(gallery, data["classes"], split, videos, pool)
        pools["balanced"] = pool
    if not pools:
        raise ValueError("Prepare and inspect references with --review before screening")
    subset = {
        k: r
        for k, r in gallery.samples.items()
        if split["sources"][r["sha256"]]["group"] in split["screen_groups"]
    }
    reduced = replace(gallery, samples=subset)
    if any(q["target"] not in subset for q in gallery.queries):
        raise ValueError("Screen lost a development query")
    dest = directory / "screen"
    dest.mkdir(exist_ok=True)
    save(dest / "sample_ids.json", list(subset))
    results = defaultdict(list)
    fresh, controls = {}, []
    text = gallery.workspace / "templates" / f"{gallery.dataset}-text.npz"
    one = {"fixed": FIXED}
    for (variant, sid), path in records.items():
        if path and variant in ("text", "supplied", "context-25", "matched-crop-25", "context-50"):
            frames, hashes, _, _, _ = predictions(gallery, variant, path, sid)
            frames = {k: v for k, v in frames.items() if k in subset}
            evaluate(
                reduced,
                variant,
                frames,
                dict(hashes, subset=digest(list(subset))),
                [],
                dest,
                split,
                results,
                dict.fromkeys(
                    (
                        "decode_s",
                        "inference_s",
                        "postprocess_s",
                        "peak_cuda_bytes",
                        "index_bytes",
                        "large_frames",
                        "eligible_targets",
                    )
                ),
                controls=one,
                tune=False,
            )
    for pool, folder in pools.items():
        for source in ("context", "matched-crop"):
            candidates = [(25, 1)]
            if source == "context":
                candidates += [(p, 1) for p in (10, 15, 35, 50)] + [(25, k) for k in (2, 3)]
            examples = None
            for percent, count in candidates:
                name = f"{source}-{percent}"
                if count > 1:
                    name += f"-k{count}"
                if pool != "original":
                    name = pool + "-" + name
                if any(v == name for v, _ in records):
                    continue
                if examples is None:
                    examples = encode(folder, gallery.dataset, source, directory, model, device, runtime())
                archive, mapping = blend(text, examples, percent, count)
                fresh[name] = archive, mapping
                if percent == 25 and count == 1:
                    controls.append(name)
                log(f"{gallery.dataset} · screening {name} on {len(subset)} frames")
                run = extract(
                    directory / "inference", list(subset.values()), videos, model, device, archive, mapping
                )
                frames, hashes, stats = measured(run, reduced, results, name)
                evaluate(
                    reduced, name, frames, hashes, [], dest, split, results, stats, controls=one, tune=False
                )
    report(
        dest,
        reduced,
        results,
        ["Screening gallery only. Cached control costs refer to the full gallery and are omitted."],
        stage="development screen",
    )
    new = [r for r in results["comparison"] if r["variant"] in fresh]
    if new:
        winner = max(new, key=quality)["variant"]
        for name in dict.fromkeys([*controls, winner]):
            log(f"{gallery.dataset} · full gallery {name}")
            run = extract(
                directory / "inference", list(gallery.samples.values()), videos, model, device, *fresh[name]
            )
            frames, hashes, stats = measured(run, gallery, tables, name)
            evaluate(gallery, name, frames, hashes, [], directory, split, tables, stats, tune=False)
            records[name, ""] = run


def final(gallery, directory, split):
    """Freeze both scoring rules and inputs before looking at a reviewed target's rank."""
    data = read(directory / "targets.json")
    questions = reviewed_queries(data, gallery, split)
    best = read(directory / "candidate.json")["candidate"]
    if not best or best["setting"] != asdict(CONTROLS[best["rule"]]):
        raise ValueError("Freeze an available fixed rule first")
    choices = [("supplied", "spot"), (best["variant"], best["rule"])]
    dest = directory / "final"
    dest.mkdir(exist_ok=True)
    inputs = read(directory / "finalists.json")
    plans = []
    for variant, name in dict.fromkeys(choices):
        if variant not in inputs:
            raise ValueError(f"Final evaluation requires original predictions for {variant}")
        item = inputs[variant]
        path = directory / item["path"]
        if any(sha256(path / k) != v for k, v in item["hashes"].items()):
            raise ValueError("Changed finalist predictions")
        plans.append(dict(variant=variant, rule=name, setting=asdict(CONTROLS[name]), **item))
    freeze(
        dest / "plan.json",
        {
            "queries": questions,
            "split": digest(split),
            "plans": plans,
            "seed": SEED,
            "scenarios": list(map(list, SCENARIOS)),
            "trials": TRIALS,
            "metrics": ["hit_at_5", "mrr", "hit_at_1", "miss_rate"],
        },
    )
    if (dest / "complete.json").exists():
        for name, checksum in read(dest / "complete.json").items():
            if sha256(dest / name) != checksum:
                raise ValueError("Final report changed")
        return
    held = replace(gallery, queries=questions)
    tables = defaultdict(list)
    for item in plans:
        variant, rule = item["variant"], item["rule"]
        path = directory / item["path"]
        if item["fresh"]:
            frames, hashes, stats = measured(path, held, tables, variant)
        else:
            frames, hashes, stats, counts, large = predictions(gallery, variant, path, item["selection"])
            stats["eligible_targets"] = coverage(held, variant, frames, counts, large, tables)
        evaluate(
            held,
            variant,
            frames,
            hashes,
            [],
            dest,
            split,
            tables,
            stats,
            controls={rule: CONTROLS[rule]},
            tune=False,
        )
    report(dest, held, tables, ["One frozen test. Do not tune on these results."], stage="independent test")
    save(dest / "complete.json", {p.name: sha256(p) for p in dest.iterdir() if p.is_file()})


def finalists(directory, records, tables):
    winner = candidate(tables)
    if not winner:
        return
    selected = {}
    for (variant, sid), path in records.items():
        if variant in ("supplied", winner["variant"]) and path:
            selected[variant] = {
                "path": str(path),
                "fresh": path.is_relative_to(directory),
                "selection": sid,
                "hashes": {k: sha256(path / k) for k in ("predictions.jsonl", "summary.json")},
            }
    save(directory / "finalists.json", selected)
