"""Build paired full-frame and tight-crop visual prompts from a frozen YOLOE run."""

import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .dataset import read, save, saved_plan, write_manifest
from .samples import decode, read_manifest, sha256
from .study import load_inputs


def _candidates(result, _wanted):
    """Keep proposals for the complete vocabulary, including labels absent from the queries."""
    width, height = result["width"], result["height"]
    boxes = []
    for det in result["detections"]:
        left, top, right, bottom = det["xyxy"]
        if not (0 <= left < right <= width and 0 <= top < bottom <= height and 0 <= det["confidence"] <= 1):
            raise ValueError(f"Invalid proposal {det}")
        box = [math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)]
        w, h = box[2] - box[0], box[3] - box[1]
        if min(w, h) >= 12 and w * h <= 0.4 * width * height:
            boxes.append((det["label"], det["confidence"], box, [width, height]))
    return boxes


def propose(experiment, dataset, labels, variants, count, *, allowed=None, groups=None):
    """Rank proposals per label, keeping at most one per source video and excluding all targets."""
    best = {label: {} for label in labels}
    for variant in variants:
        queries, sources, frames, _, _ = load_inputs(experiment, dataset, variant, extract=_candidates)
        excluded = {sources[q["target"]] for q in queries}
        for sample, boxes in frames.items():
            video = sources[sample]
            if video in excluded or (allowed is not None and video not in allowed):
                continue
            if groups is not None:
                video = groups[video]
            for label, confidence, box, size in boxes:
                if label not in best:
                    continue
                previous = best[label].get(video)
                if previous is None or confidence > previous["confidence"]:
                    best[label][video] = {
                        "id": sample,
                        "xyxy": box,
                        "size": size,
                        "variant": variant,
                        "confidence": confidence,
                    }
    chosen = {}
    for label, videos in best.items():
        if not videos:
            raise ValueError(f"No eligible {label!r} proposals outside the query videos")
        chosen[label] = sorted(videos.values(), key=lambda v: (-v["confidence"], v["id"]))[:count]
    return chosen


def _inputs(workspace, experiment, dataset):
    plan = saved_plan(experiment)
    manifest = experiment / "manifests" / f"{dataset}.jsonl"
    text = workspace / "templates" / f"{dataset}-text.npz"
    if plan["dataset"] != dataset or sha256(manifest) != plan["manifest_sha256"]:
        raise ValueError(f"Dataset or manifest differs from the plan in {experiment}")
    if sha256(text) != plan["templates"][text.stem]:
        raise ValueError(f"Text cache differs from the plan in {experiment}")
    with np.load(text, allow_pickle=False) as archive:
        labels = archive["names"].tolist()
    return plan, manifest, labels


def _selection(path, experiment, dataset, manifest, labels):
    """Recheck video disjointness on edits, changed queries and cached replays."""
    selection = read(path)
    classes = selection["classes"]
    if selection["manifest_sha256"] != sha256(manifest) or set(classes) != set(labels):
        raise ValueError(f"Manifest or labels differ from {path}")
    with manifest.open(encoding="utf-8") as lines:
        samples = {row["id"]: row for row in map(json.loads, lines)}
    queries = read(experiment / f"{dataset}-queries.json")
    excluded = {samples[q["target"]]["sha256"] for q in queries}
    selected = {}
    for label, examples in classes.items():
        if not examples:
            raise ValueError(f"Keep at least one example for {label!r}")
        for item in examples:
            row = samples[item["id"]]
            if row["sha256"] in excluded:
                raise ValueError(f"Prompt {row['id']} belongs to a query video")
            selected[row["id"]] = row
    return classes, selected


def _export(folder, dataset, classes, selected, videos):
    manifest = folder / "references.jsonl"
    write_manifest(manifest, selected.values())
    read_manifest(manifest, videos)  # Verify paths and file hashes before decoding.
    regions, crops = {}, {}
    (folder / "frames").mkdir()
    for index, (label, examples) in enumerate(classes.items()):
        regions[label] = []
        crops[label] = f"crops/{index:02}"
        (folder / crops[label]).mkdir(parents=True)
        for number, item in enumerate(examples):
            frame = decode(videos, selected[item["id"]])
            box = item["xyxy"]
            if list(frame.size) != item["size"] or len(box) != 4 or any(type(x) is not int for x in box):
                raise ValueError(f"Check frame size and integer xyxy for {item['id']}")
            lft, top, right, bottom = box
            if not (0 <= lft < right <= frame.width and 0 <= top < bottom <= frame.height):
                raise ValueError(f"Invalid xyxy for {item['id']}: {box}")
            image = f"frames/{index:02}-{number:02}.png"
            frame.save(folder / image)
            frame.crop(box).save(folder / crops[label] / f"{number:02}.png")
            regions[label].append({"image": image, "xyxy": box})
    save(folder / f"templates-{dataset}-context.json", {"regions": regions})
    save(folder / f"templates-{dataset}-matched-crop.json", {"images": crops})
    page = Path(__file__).with_name("context_review.html").read_text(encoding="utf-8")
    data = {"dataset": dataset, "selection": read(folder / "selection.json"), "regions": regions}
    payload = json.dumps(data).replace("<", "\\u003c")
    (folder / "review.html").write_text(page.replace("{{DATA}}", payload), encoding="utf-8")


def context_folder(
    workspace, experiment, dataset, *, count=None, variants=("text", "supplied"), videos=None, plan_only=False
):
    """Prepare when count is given. Otherwise require a previously materialized selection."""
    root = workspace / "prompts" / experiment.name
    path = root / "selection.json"
    plan, manifest, labels = _inputs(workspace, experiment, dataset)
    if count is not None and not path.exists():
        classes = propose(experiment, dataset, labels, variants, count)
        root.mkdir(parents=True, exist_ok=True)
        save(path, {"manifest_sha256": plan["manifest_sha256"], "classes": classes})
    if not path.is_file():
        raise FileNotFoundError(f"Run examples/prepare_context_prompts.py for {dataset} first")
    classes, selected = _selection(path, experiment, dataset, manifest, labels)
    if plan_only:
        return path
    folder = root / sha256(path)[:16]
    if not folder.exists():
        if count is None:
            raise FileNotFoundError(f"Run examples/prepare_context_prompts.py to materialize {path}")
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "templates"
            stage.mkdir()
            shutil.copyfile(path, stage / "selection.json")
            _export(stage, dataset, classes, selected, videos or Path(plan["videos"]))
            files = {p.relative_to(stage).as_posix(): sha256(p) for p in stage.rglob("*") if p.is_file()}
            save(stage / "checksums.json", files)
            stage.rename(folder)
    else:
        checksums = read(folder / "checksums.json")
        if any(sha256(folder / name) != digest for name, digest in checksums.items()):
            raise ValueError(f"Generated prompt files changed in {folder}. Edit {path} and prepare again.")
    return folder
