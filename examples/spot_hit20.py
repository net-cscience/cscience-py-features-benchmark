"""Replay SPOT's approximate board with optional plain-language object groups and Hit@20 first."""

import argparse
from pathlib import Path

import numpy as np

from cscience.features.benchmark.dataset import read, save
from cscience.features.benchmark.optimization.inputs import SCENARIOS, SEED, TRIALS, rows
from cscience.features.benchmark.placements import (
    Candidates,
    Setting,
    confidence_weights,
    geometry,
    normalized,
    placements,
    replay,
)
from cscience.features.benchmark.ranking import validate
from cscience.features.benchmark.samples import sha256
from cscience.features.benchmark.study import metrics, write_table


def grouped_ranks(frames, query, points, groups):
    """Use every stored detection at most once, even across overlapping groups."""
    setting = Setting("position_size", 0.10, 0.25, "mean", 0.0, None)
    names = list(dict.fromkeys(p["label"] for p in query["pins"]))
    allowed = {name: groups[name] if groups is not None else [name] for name in names}
    if any(
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(s, str) and s.strip() for s in labels)
        or len(set(labels)) != len(labels)
        for labels in allowed.values()
    ):
        raise ValueError("Expected a nonempty list of distinct detector labels per group")
    labels = set().union(*allowed.values())
    if len(labels) == sum(map(len, allowed.values())):
        # Disjoint groups and repeated identical pins can use the original fast path.
        mapped = {
            key: {
                name: [box for label in members for box in detections.get(label, ())]
                for name, members in allowed.items()
            }
            for key, detections in frames.items()
        }
        return replay(mapped, query, points, [setting])[0]

    # Keep one column per physical detection. A group affects eligibility, never the column ID.
    count = len(query["pins"])
    packed, classes = {}, []
    for key in sorted(frames):
        found = [(k, box) for k, boxes in frames[key].items() if k in labels for box in boxes]
        if len(found) >= count:
            packed[key] = {"any": [box for _, box in found]}
            classes.extend(label for label, _ in found)
    index = Candidates(packed, {"target": query["target"], "pins": [{"label": "any"}] * count})
    if index.target is None:
        return np.zeros(len(points), dtype=int)
    weights = confidence_weights(index.boxes, setting)
    masks = [weights * np.isin(classes, allowed[pin["label"]]) for pin in query["pins"]]
    batch = max(1, 500_000 // (count * len(classes)))
    parts = []
    for start in range(0, len(points), batch):
        chunk = points[start : start + batch]
        values = [
            geometry(index.boxes, chunk[:, i], setting.rule, setting.sigma) * mask
            for i, mask in enumerate(masks)
        ]
        parts.append(index.ranks(values, geometric=False))
    return np.concatenate(parts)


def measures(ranks):
    return {"hit_at_20": np.mean((ranks > 0) & (ranks <= 20)), **metrics(ranks)}


def compare(predictions, queries, groups, output):
    questions = read(queries)
    aliases = read(groups) if groups else None
    if not questions or len({q["name"] for q in questions}) != len(questions):
        raise ValueError("Provide uniquely named queries")
    frames = {}
    for item in rows(predictions):
        result = item["result"]
        if item["id"] in frames:
            raise ValueError("Duplicate frame ID")
        frames[item["id"]] = normalized(result, {b["label"] for b in result["detections"]})

    details = []
    ranks = []
    for q, blocks in zip(questions, placements(questions, SCENARIOS, TRIALS, SEED), strict=True):
        validate(q)
        if q["target"] not in frames:
            raise ValueError("Target outside gallery")
        points = np.concatenate(blocks)
        points[:, :, 2:] = np.maximum(points[:, :, 2:], 0.035)
        half = points[:, :, 2:] / 2
        points[:, :, :2] = np.clip(points[:, :, :2], half, 1 - half)
        values = grouped_ranks(frames, q, points, aliases)
        ranks.append(values)
        details.append(dict(query=q["name"], target=q["target"], rank=int(values[0]), **measures(values[1:])))

    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "predictions": sha256(predictions),
        "queries": sha256(queries),
        "groups": aliases,
        "frames": len(frames),
        "seed": SEED,
        "scenarios": SCENARIOS,
        "trials": TRIALS,
        "primary": "noisy_hit_at_20",
    }
    save(output / "plan.json", plan)
    write_table(output / "per_query.csv", details)
    rank_array = np.stack(ranks)
    np.savez_compressed(output / "ranks.npz", ranks=rank_array)
    write_table(
        output / "comparison.csv",
        [
            dict(placement="noisy", **measures(rank_array[:, 1:].ravel())),
            dict(placement="exact", **measures(rank_array[:, 0])),
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("predictions", "queries", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--groups", type=Path, help="Optional display names mapped to stored labels")
    args = parser.parse_args()
    compare(args.predictions, args.queries, args.groups, args.output)
