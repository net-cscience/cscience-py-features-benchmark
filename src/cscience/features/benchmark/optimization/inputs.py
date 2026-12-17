"""Verify saved artifacts without resolving weights, opening videos or importing Torch."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..dataset import DEFAULT_SHA256, read, saved_plan
from ..placements import Setting, normalized
from ..ranking import validate
from ..samples import sha256
from ..study import load_inputs

SEED = 20261215
TRIALS = 100
SCENARIOS = ((0, 0), (0.025, 0), (0.05, 0), (0, 0.20), (0.05, 0.20), (0.10, 0.20))
EXPECTED = {"lhe-full-v1": (560, 70, 8, 4), "mvk-full-v1": (19140, 3190, 10, 5)}
HASH = re.compile("[0-9a-f]{64}")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def find_workspace(root, explicit, experiments):
    if explicit:
        return Path(explicit).expanduser().resolve()
    runs = root / "runs"
    found = {}
    for folder in runs.rglob("spot_benchmark*"):
        matches = {}
        for name in experiments:
            exp = folder / "results" / name
            manifest = exp / "manifests" / (name.rsplit("-", 2)[0] + ".jsonl")
            if (exp / "plan.json").is_file() and manifest.is_file():
                actual = sha256(manifest)
                if actual == read(exp / "plan.json").get("manifest_sha256"):
                    matches[name] = actual
        if matches:
            found[folder] = matches
    if not found:
        return runs / "spot_benchmark"
    best = max(map(len, found.values()))
    choices = [p for p, v in found.items() if len(v) == best]
    if len(choices) > 1:
        raise ValueError(f"Select --workspace explicitly. Matching manifests {found}")
    return choices[0]


def video_root(override, plan, workspace, dataset):
    if override:
        return Path(override).expanduser().resolve()
    candidates = [workspace.parent.parent / "data" / dataset / "vid", workspace / "videos" / dataset]
    if plan.get("videos"):
        candidates.append(workspace / plan["videos"])
    return next((p.resolve() for p in candidates if p.is_dir()), None)


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def archive_labels(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Changed embedding cache {path}")
    with np.load(path, allow_pickle=False) as cache:
        labels = cache["names"].tolist()
        vectors = cache["embeddings"]
        if (
            cache["model"].item() != "yoloe-26x"
            or len(set(labels)) != len(labels)
            or not labels
            or vectors.shape[:2] != (1, len(labels))
            or vectors.ndim != 3
            or not np.isfinite(vectors).all()
        ):
            raise ValueError(f"Invalid prompt cache {path}")
        return labels


@dataclass
class Gallery:
    workspace: Path
    experiment: Path
    dataset: str
    plan: dict
    samples: dict
    queries: list
    labels: list
    inputs: dict

    @classmethod
    def open(cls, workspace, dataset, suffix):
        exp = workspace / "results" / f"{dataset}-{suffix}"
        plan = saved_plan(exp)
        manifest = exp / "manifests" / f"{dataset}.jsonl"
        questions = exp / f"{dataset}-queries.json"
        inputs = {"manifest": sha256(manifest), "queries": sha256(questions)}
        if (
            plan["dataset"] != dataset
            or plan["manifest_sha256"] != inputs["manifest"]
            or plan["model_sha256"] != DEFAULT_SHA256
        ):
            raise ValueError(f"Wrong dataset, manifest or checkpoint in {exp}")
        samples, times, paths = {}, defaultdict(list), {}
        for row in rows(manifest):
            key, source, time = row["id"], row["sha256"], row["time_s"]
            if (
                not key
                or key in samples
                or row["kind"] != "video"
                or not HASH.fullmatch(source)
                or not math.isfinite(time)
                or time < 0
                or (times[source] and times[source][-1] >= time)
                or paths.setdefault(source, row["path"]) != row["path"]
            ):
                raise ValueError(f"Invalid or duplicate sample {key}")
            times[source].append(time)
            samples[key] = row
        if (
            not samples
            or len(set(paths.values())) != len(paths)
            or any(len(x) != plan["frames"] for x in times.values())
        ):
            raise ValueError("Incomplete or duplicated video samples")
        queries = read(questions)
        if not queries or len({q["name"] for q in queries}) != len(queries):
            raise ValueError("Expected uniquely named queries")
        for q in queries:
            validate(q)
            if q["target"] not in samples:
                raise ValueError("Unknown target")
        refs = workspace / "references" / f"{dataset}.json"
        if refs.exists():
            by_name = {q["name"]: q for q in read(refs)}
            for q in queries:
                ref = by_name.get(q["name"])
                target = samples[q["target"]]
                if ref and (
                    ref["pins"] != q["pins"] or any(ref[k] != target[k] for k in ("sha256", "time_s"))
                ):
                    raise ValueError(f"Reference differs from {q['name']}")
        counts = (
            len(samples),
            len(times),
            len(queries),
            len({samples[q["target"]]["sha256"] for q in queries}),
        )
        if exp.name in EXPECTED and counts != EXPECTED[exp.name]:
            raise ValueError(f"{exp.name} counts {counts} differ from {EXPECTED[exp.name]}")
        labels = []
        for name in (dataset + "-text", dataset):
            path = workspace / "templates" / (name + ".npz")
            if path.is_file():
                names = archive_labels(path, plan["templates"][name])
                if labels and set(labels) != set(names):
                    raise ValueError("Vocabulary mismatch")
                labels = labels or names
        if labels and any(p["label"] not in labels for q in queries for p in q["pins"]):
            raise ValueError("Unknown query label")
        return cls(workspace, exp, dataset, plan, samples, queries, labels, inputs)

    def variants(self):
        for variant in ("text", "supplied"):
            yield variant, self.experiment / "runs" / f"{self.dataset}-{variant}", ""
        mixes = self.workspace / "mixes" / self.experiment.name
        for path in sorted(mixes.glob("*/plan.json")):
            plan = read(path)
            mix = plan["mix"]
            source = mix.get("prompt_source", "visual")
            variant = f"{source}-{mix['percent']}"
            run = path.parent / "runs" / f"{self.dataset}-supplied"
            if not (run / "summary.json").exists():
                continue
            if (
                mix["plan"] != self.plan
                or path.parent.name != f"{variant}-{digest(mix)[:16]}"
                or plan["manifest_sha256"] != self.inputs["manifest"]
            ):
                raise ValueError(f"Unexpected blend provenance {path}")
            archive = path.parent / "templates" / f"{self.dataset}.npz"
            if archive.exists():
                names = archive_labels(archive, plan["templates"][self.dataset])
                if self.labels and names != self.labels:
                    raise ValueError("Blended labels differ from text order")
            selection = mix.get("selection", "")
            if selection:
                parent = self.workspace / "prompts" / self.experiment.name / selection
                visual = parent / f"{self.dataset}-{source}.npz"
                if visual.is_file() and sha256(visual) != mix["visual_sha256"]:
                    raise ValueError(f"Changed visual endpoint {visual}")
            yield variant, run, selection


def verify_selection(gallery, selection):
    """Bind the context/crop pair to the same objects and full-frame pixels."""
    if not re.fullmatch("[0-9a-f]{16}", selection):
        raise ValueError("Invalid selection ID")
    directory = gallery.workspace / "prompts" / gallery.experiment.name / selection
    path = directory / "selection.json"
    data = read(path)
    if sha256(path)[:16] != selection or data["manifest_sha256"] != gallery.inputs["manifest"]:
        raise ValueError("Changed selection or gallery")
    for name, checksum in read(directory / "checksums.json").items():
        if sha256(directory / name) != checksum:
            raise ValueError(f"Changed prompt file {name}")
    regions = read(directory / f"templates-{gallery.dataset}-context.json")["regions"]
    crops = read(directory / f"templates-{gallery.dataset}-matched-crop.json")["images"]
    sources = set()
    if set(data["classes"]) != set(gallery.labels or regions) or set(crops) != set(regions):
        raise ValueError("Selection vocabulary mismatch")
    refs = {r["id"]: r for r in rows(directory / "references.jsonl")}
    for label, objects in data["classes"].items():
        for i, (obj, region) in enumerate(zip(objects, regions[label], strict=True)):
            row = gallery.samples[obj["id"]]
            sources.add(row["sha256"])
            if refs[obj["id"]] != row or region["xyxy"] != obj["xyxy"]:
                raise ValueError("Prompt sample or box mismatch")
            with (
                Image.open(directory / region["image"]) as frame,
                Image.open(directory / crops[label] / f"{i:02}.png") as crop,
            ):
                actual = frame.crop(obj["xyxy"])
                if (
                    list(frame.size) != obj["size"]
                    or actual.size != crop.size
                    or actual.convert("RGB").tobytes() != crop.convert("RGB").tobytes()
                ):
                    raise ValueError("Mismatched reference pixels")
    if sources.intersection(gallery.samples[q["target"]]["sha256"] for q in gallery.queries):
        raise ValueError("Reference and target videos overlap")
    return sources


def predictions(gallery, variant, run, selection):
    """Read and validate every box, counting large frames once per class."""
    counts, large, any_large = Counter(), Counter(), 0

    def extract(result, wanted):
        nonlocal any_large
        labels = {d["label"] for d in result["detections"]}
        if gallery.labels and labels.difference(gallery.labels):
            raise ValueError(f"Unexpected labels {labels.difference(gallery.labels)}")
        found = normalized(result, labels)
        big = {k for k, boxes in found.items() if any((r - l) * (b - t) >= 0.9 for l, t, r, b, _ in boxes)}
        large.update(big)
        counts.update(found.keys())
        any_large += bool(big)
        return found

    _, _, frames, hashes, floor = load_inputs(
        gallery.experiment, gallery.dataset, variant, run, extract=extract
    )
    summary = read(run / "summary.json")
    if (
        floor != 0.05
        or summary["connector"]["configuration"]["image_size"] != 640
        or hashes["files"]["model"] != gallery.plan["model_sha256"]
    ):
        raise ValueError(f"Expected raw 640px predictions at 0.05 in {run}")
    if variant not in ("text", "supplied") and (
        hashes["files"]["templates"] != read(run.parents[1] / "plan.json")["templates"][gallery.dataset]
    ):
        raise ValueError("Mixed template hash mismatch")
    if selection:
        hashes["selection"] = selection
    stats = {k: summary.get(k) for k in ("decode_s", "inference_s", "postprocess_s", "peak_cuda_bytes")}
    stats.update(index_bytes=(run / "predictions.jsonl").stat().st_size, large_frames=any_large)
    return frames, hashes, stats, counts, large


def saved_studies(gallery):
    """Index by variant and selection. A partial or stale plan cannot silently replace a larger grid."""
    result = defaultdict(list)
    root = gallery.workspace / "studies" / gallery.experiment.name
    for path in sorted(root.glob("*/*/plan.json")):
        plan = read(path)
        if (
            plan["seed"] != SEED
            or plan["trials"] != TRIALS
            or tuple(map(tuple, plan["scenarios"])) != SCENARIOS
        ):
            continue
        inputs = plan["inputs"]
        if (
            plan["version"] != 1
            or plan["experiment"] != gallery.experiment.name
            or plan["dataset"] != gallery.dataset
            or plan["variant"] != path.parent.parent.name
            or path.parent.name != digest(plan)[:16]
            or inputs["files"]["model"] != DEFAULT_SHA256
            or not HASH.fullmatch(inputs["files"]["templates"])
            or any(inputs[k] != v for k, v in gallery.inputs.items())
            or not all(HASH.fullmatch(inputs[k]) for k in ("predictions", "summary"))
        ):
            raise ValueError(f"Stale or invalid study {path}")
        variant = plan["variant"]
        if variant.startswith(("matched-crop-", "context-")) and not re.fullmatch(
            "[0-9a-f]{16}", inputs.get("selection", "")
        ):
            raise ValueError(f"Missing selection identity in {path}")
        if variant in ("text", "supplied"):
            key = gallery.dataset + ("-text" if variant == "text" else "")
            if inputs["files"]["templates"] != gallery.plan["templates"][key]:
                raise ValueError(f"Template mismatch in {path}")
        result[variant, inputs.get("selection", "")].append(path.parent)
    return result


def settings_for(plan):
    settings = [
        Setting(**{**s, "penalty": tuple(s["penalty"]) if s["penalty"] else None}) for s in plan["settings"]
    ]
    if not settings or any(s.confidence < 0.05 for s in settings):
        raise ValueError("Invalid study or threshold below the extraction floor")
    return settings
