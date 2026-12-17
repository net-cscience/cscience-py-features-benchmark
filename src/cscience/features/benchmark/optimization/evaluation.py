"""Paired replay, leave-one-video-out selection and source-cluster uncertainty."""

from collections import Counter
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from ..dataset import read, save
from ..placements import Setting, grid, placements, replay
from ..samples import sha256
from ..study import metrics
from .inputs import SCENARIOS, SEED, TRIALS, digest, settings_for

FIXED = Setting("position_size", 0.065, 0.25, "mean", 0.05, None)
CONTROLS = {
    "fixed": FIXED,
    "spot": Setting("resized", None, 1, "mean", 0.05, None),
    "hard-25": replace(FIXED, confidence=0.25),
    "ignore-confidence": replace(FIXED, power=0),
    "linear-confidence": replace(FIXED, power=1),
    "geometric": replace(FIXED, aggregation="geometric"),
    "relaxed-size": replace(FIXED, rule="size_relaxed"),
    "strict-size": replace(FIXED, rule="size_strict"),
}
WIDTH = 1 + TRIALS * (len(SCENARIOS) - 1)


def default_grid(queries):
    return grid(
        (0.03, 0.05, 0.065, 0.08, 0.10, 0.15),
        (0, 0.25, 0.5, 0.75, 1),
        (0.05, 0.10, 0.15, 0.25),
        (None, (0.45, 0.60), (0.60, 0.95), (0.80, 0.98)),
        any(len(q["pins"]) > 1 for q in queries),
    )


def choose_folds(ranks, settings, videos, floor=None):
    """Use the saved block-wise averaging order, including its floating-point tie behavior."""
    allowed = [i for i, s in enumerate(settings) if floor is None or s.confidence == floor]
    if not allowed or len(set(videos)) < 2:
        return None
    blocks = [metrics(b) for b in np.split(ranks[:, :, 1:], len(SCENARIOS) - 1, axis=-1)]
    quality = [np.mean([b[k] for b in blocks], axis=0) for k in ("hit_at_5", "mrr")]
    quality.append(metrics(ranks[:, :, :1])["mrr"])
    chosen = np.empty(len(videos), dtype=int)
    for video in sorted(set(videos)):
        held = np.asarray(videos) == video
        chosen[held] = max(allowed, key=lambda i: tuple(scores[~held, i].mean() for scores in quality))
    return chosen


def paired_interval(differences, groups):
    """Resample whole groups, keeping query weights and paired placements together."""
    unique, index = np.unique(groups, return_inverse=True)
    if len(unique) < 2:
        return None, None
    totals = np.bincount(index, weights=differences)
    counts = np.bincount(index)
    draws = np.random.default_rng(SEED).integers(len(unique), size=(4000, len(unique)))
    return tuple(np.quantile(totals[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975]))


def read_ranks(path, n, gallery_size):
    with np.load(path, allow_pickle=False) as data:
        ranks = data["ranks"]
    if (
        ranks.shape != (n, WIDTH)
        or ranks.dtype.kind not in "iu"
        or (ranks < 0).any()
        or (ranks > gallery_size).any()
    ):
        raise ValueError(f"Invalid ranks in {path}")
    return ranks


def checkpoint(path, frames, query, samples, settings, gallery_size):
    receipt = path.with_suffix(".json")
    if receipt.exists() and path.exists() and read(receipt)["sha256"] == sha256(path):
        return read_ranks(path, len(settings), gallery_size)
    ranks = replay(frames, query, samples, settings)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, ranks=ranks)
    tmp.replace(path)
    save(receipt, {"sha256": sha256(path)})
    return ranks


def matrices(gallery, frames, hashes, studies, out, *, controls=CONTROLS, tune=True):
    """Reuse the largest compatible saved sweep. Only compute missing settings and queries."""
    plans = [(path, read(path / "plan.json")) for path in studies]
    if hashes is not None:
        plans = [(path, plan) for path, plan in plans if plan["inputs"] == hashes]
        if studies and not plans:
            raise ValueError(f"Prediction provenance differs from {studies}")
    selected = max(plans, key=lambda item: len(item[1]["settings"]), default=None)
    if selected:
        study, plan = selected
        hashes = plan["inputs"]
        saved = settings_for(plan)
    else:
        study, saved = None, []
    if frames is None and not saved:
        raise FileNotFoundError("No predictions or compatible checkpoints")
    sweep = saved or (default_grid(gallery.queries) if tune else [])
    extra = [s for s in dict.fromkeys(controls.values()) if s not in sweep and frames is not None]
    settings = sweep + extra
    key = digest(
        {
            "inputs": hashes,
            "queries": gallery.queries,
            "settings": [asdict(s) for s in settings],
            "seed": SEED,
            "trials": TRIALS,
            "scenarios": SCENARIOS,
            "version": 1,
        }
    )
    cache = out / "checkpoints" / key[:16]
    cache.mkdir(parents=True, exist_ok=True)
    matrices, evidence, latency = [], {}, []
    draws = placements(gallery.queries, SCENARIOS, TRIALS, SEED)
    for i, (q, blocks) in enumerate(zip(gallery.queries, draws, strict=True), 1):
        samples = np.concatenate(blocks)
        path = study / "checkpoints" / f"{i:04}.npz" if study else None
        parts = []
        if path and path.exists():
            parts.append(read_ranks(path, len(saved), len(gallery.samples)))
            evidence[path.name] = sha256(path)
        missing = extra if parts else settings
        if missing:
            if frames is None:
                raise FileNotFoundError(f"Incomplete rank study {path}")
            file = cache / f"{i:04}-{'extra' if parts else 'all'}.npz"
            parts.append(checkpoint(file, frames, q, samples, missing, len(gallery.samples)))
        matrix = np.concatenate(parts, axis=0)
        if frames is not None and FIXED in settings:
            start = perf_counter()
            single = replay(frames, q, samples[:1], [FIXED])[0, 0]
            latency.append((perf_counter() - start) * 1000)
            if matrix[settings.index(FIXED), 0] != single:
                raise ValueError(f"Exact fixed rank differs from predictions for {q['name']}")
        matrices.append(matrix)
    receipt = cache / "source.json"
    if receipt.exists():
        previous = read(receipt)
        if any(previous["checksums"].get(k, v) != v for k, v in evidence.items()):
            raise ValueError("Changed saved rank checkpoint")
    save(
        receipt,
        {
            "inputs": hashes,
            "study": str(study) if study else None,
            "checksums": evidence,
            "settings": [asdict(s) for s in settings],
        },
    )
    return np.stack(matrices), settings, len(sweep), latency, study


def diagnostics(query, frame, setting, rank):
    needed = Counter(p["label"] for p in query["pins"])
    available = {k: [b[4] for b in frame.get(k, [])] for k in needed}
    if not all(available.values()):
        reason = "missing class"
    elif any(len(available[k]) < n for k, n in needed.items()):
        reason = "too few instances"
    elif not rank:
        pins = np.array(
            [[[p["x"], p["y"], p.get("width", 0.25), p.get("height", 0.25)] for p in query["pins"]]]
        )
        relaxed = replace(setting, confidence=0.05, penalty=None)
        possible = replay({query["target"]: frame}, query, pins, [relaxed])[0, 0]
        reason = "cutoff rejection" if possible else "wrong location"
    else:
        reason = "ranking loss" if rank > 5 else "hit"
    return reason, available


def scores(ranks):
    return {
        prefix + k: v
        for prefix, block in (("exact_", ranks[:, :1]), ("noisy_", ranks[:, 1:]))
        for k, v in metrics(block).items()
    }


def evaluate(
    gallery, variant, frames, hashes, studies, out, split, tables, stats, *, controls=CONTROLS, tune=True
):
    ranks, settings, n, latency, study = matrices(
        gallery, frames, hashes, studies, out, controls=controls, tune=tune
    )
    videos = [gallery.samples[q["target"]]["sha256"] for q in gallery.queries]
    groups = [split["sources"][v]["group"] for v in videos]
    selections = {}
    if tune and n:
        for name, threshold in (("saved-selector", None), ("floor-05", 0.05)):
            ids = choose_folds(ranks[:, :n], settings[:n], videos, threshold)
            if ids is not None:
                selections[name] = ids
    for name, control in controls.items():
        if control in settings:
            selections[name] = [settings.index(control)] * len(videos)
    if not selections:
        raise ValueError("No applicable controls or independent folds")
    for name, indices in selections.items():
        base = {"dataset": gallery.dataset, "variant": variant, "rule": name}
        result = ranks[np.arange(len(indices)), indices]
        measures = scores(result)
        summary = {k: v.mean() for k, v in measures.items()}
        tables["comparison"].append(
            dict(
                **base,
                **summary,
                samples=len(gallery.samples),
                queries=len(videos),
                videos=len(set(videos)),
                groups=len(set(groups)),
                grid=n,
                study=study.name if study else "",
                fixed_query_ms=np.mean(latency) if latency else None,
                **stats,
            )
        )
        for video in sorted(set(videos)):
            mask = np.array(videos) == video
            tables["per_video"].append(
                dict(
                    **base,
                    video=video,
                    group=split["sources"][video]["group"],
                    queries=int(mask.sum()),
                    **{k: v[mask].mean() for k, v in measures.items()},
                )
            )
        slices = {}
        for i, query in enumerate(gallery.queries):
            pins = query["pins"]
            labels = {p["label"] for p in pins}
            tags = {"site/" + split["sources"][videos[i]]["site"], "single" if len(pins) == 1 else "multiple"}
            tags.update("label/" + label for label in labels)
            if len(labels) < len(pins):
                tags.add("repeated")
            if any(p.get("width", 0.25) * p.get("height", 0.25) < 0.01 for p in pins):
                tags.add("small")
            if any(min(p["x"], p["y"], 1 - p["x"], 1 - p["y"]) < 0.15 for p in pins):
                tags.add("peripheral")
            if query.get("occluded"):
                tags.add("occluded")
            for tag in sorted(tags):
                slices.setdefault(tag, []).append(i)
        for tag, members in slices.items():
            tables["subgroups"].append(
                dict(
                    **base,
                    subgroup=tag,
                    queries=len(members),
                    groups=len({groups[i] for i in members}),
                    **{k: v[members].mean() for k, v in measures.items()},
                )
            )
        for i, q in enumerate(gallery.queries):
            s = settings[indices[i]]
            rank = int(result[i, 0])
            row = dict(**base, query=q["name"], target=q["target"], video=videos[i], group=groups[i])
            tables["per_query"].append(
                dict(
                    **row,
                    pins=len(q["pins"]),
                    setting=int(indices[i]),
                    config=asdict(s),
                    rank=rank,
                    **{k: v[i] for k, v in measures.items()},
                )
            )
            if frames is not None:
                reason, available = diagnostics(q, frames.get(q["target"], {}), s, rank)
                tables["errors"].append(dict(**row, rank=rank, reason=reason, confidences=available))
        for (shift, scale), block in zip(
            SCENARIOS[1:], np.split(result[:, 1:], len(SCENARIOS) - 1, axis=1), strict=True
        ):
            tables["conditions"].append(
                dict(**base, shift=shift, scale=scale, **{k: v.mean() for k, v in metrics(block).items()})
            )
    return study
