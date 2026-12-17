"""Benchmark adapter for several internal YOLOE prototypes per canonical class."""

from collections import defaultdict

import numpy as np

from ..dataset import read, save
from ..prompt_mix import unit, visual_cache
from ..samples import sha256
from .inputs import digest


def centers(examples, count):
    """Spherical k-means on reference vectors only, with deterministic farthest-first seeds."""
    x = unit(examples)
    if count not in (1, 2, 3):
        raise ValueError("Use one to three prototypes")
    if count == 1:
        return unit(x.mean(0, keepdims=True))
    seeds = [0]
    while len(seeds) < min(count, len(x)):
        distance = 1 - (x @ x[seeds].T).max(1)
        if distance.max() < 1e-6:
            break
        seeds.append(int(distance.argmax()))
    means = x[seeds]
    for _ in range(30):
        cluster = (x @ means.T).argmax(1)
        updated = unit([x[cluster == k].mean(0) for k in np.unique(cluster)])
        if updated.shape == means.shape and np.allclose(means, updated):
            break
        means = updated
    return means


def blend(text, examples, percent, count):
    if not 0 < percent <= 100:
        raise ValueError("Expected visual percent in (0,100]")
    with np.load(text, allow_pickle=False) as cache:
        labels = cache["names"].tolist()
        if set(labels) != set(examples) or len(labels) != len(examples):
            raise ValueError("Missing or duplicate classes")
        vectors, mapping = [], {}
        share = percent / 100
        for label, vector in zip(labels, cache["embeddings"][0], strict=True):
            for center in centers(examples[label], count):
                key = f"prototype{len(mapping)}" if count > 1 else label
                mapping[key] = label
                vectors.append(unit((1 - share) * unit(vector) + share * center))
        return {
            "names": list(mapping),
            "model": cache["model"],
            "embeddings": np.array([vectors], np.float32),
        }, mapping


def encode(folder, dataset, source, out, model, device, version):
    """One ID per reference. YOLOE returns the vectors in archive name order."""
    regions = read(folder / f"templates-{dataset}-context.json")["regions"]
    checksums = read(folder / "checksums.json")
    for name, expected in checksums.items():
        if sha256(folder / name) != expected:
            raise ValueError(f"Changed prompt {name}")
    identity = {
        "checksums": checksums,
        "source": source,
        "version": version,
        "model": sha256(model),
        "image_size": 640,
        "device": device,
    }
    directory = out / "embeddings" / digest(identity)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    prompts, labels = {}, {}
    for i, (label, items) in enumerate(regions.items()):
        for j, item in enumerate(items):
            name = f"example{len(labels)}"
            labels[name] = label
            if source == "context":
                path = folder / item["image"]
                box = item["xyxy"]
            elif source == "matched-crop":
                path = folder / f"crops/{i:02}/{j:02}.png"
                l, t, r, b = item["xyxy"]
                box = [0, 0, r - l, b - t]
            else:
                raise ValueError("Unknown prompt source")
            prompts[name] = [{"image": str(path.resolve()), "xyxy": box}]
    archive = directory / "objects-visual.npz"
    receipt = directory / "receipt.json"
    if archive.exists():
        if not receipt.exists() or sha256(archive) != read(receipt)["sha256"]:
            raise ValueError(f"Unverified visual cache {archive}")
    else:
        save(directory / "templates-objects-visual.json", {"regions": prompts})
        visual_cache(directory, "objects", lambda: model, device)
        save(receipt, {"sha256": sha256(archive), "inputs": identity})
    examples = defaultdict(list)
    with np.load(archive, allow_pickle=False) as cache:
        if cache["names"].tolist() != list(labels) or cache["model"].item() != "yoloe-26x":
            raise ValueError("Unexpected YOLOE internal IDs or checkpoint")
        for name, vector in zip(cache["names"], cache["embeddings"][0], strict=True):
            examples[labels[name]].append(vector)
    return examples


def iou(a, b):
    l, t, r, h = a
    x, y, u, v = b
    common = max(0, min(r, u) - max(l, x)) * max(0, min(h, v) - max(t, y))
    return common / ((r - l) * (h - t) + (u - x) * (v - y) - common)


def canonical(detections, mapping):
    """Suppress duplicate cross-prototype boxes for a class, preserving its adjacent instances."""
    kept = []
    for box in sorted(detections, key=lambda b: -b["confidence"]):
        name = box["label"]
        label = mapping[name]
        if any(
            other["label"] != name
            and mapping[other["label"]] == label
            and iou(box["xyxy"], other["xyxy"]) >= 0.70
            for other in kept
        ):
            continue
        kept.append(box)
    return [dict(b, label=mapping[b["label"]]) for b in kept]
