"""Freeze independent targets before examining proposals or running a sweep."""

import json
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from ..context_prompts import _export, propose
from ..dataset import read, save
from ..samples import decode, sha256
from .inputs import SEED, digest, verify_selection


def stratified(groups, seed=SEED):
    strata = defaultdict(list)
    for key, site in groups.items():
        strata[site].append(key)

    def order(key):
        return digest([seed, key])

    columns = [sorted(strata[s], key=order) for s in sorted(strata, key=order)]
    return [g for row in zip_longest(*columns) for g in row if g is not None]


def freeze(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f"Frozen inputs changed in {path}. Choose a new output directory.")
    if not path.exists():
        save(path, data)


def split_sources(gallery, refs, metadata=None, count=20):
    """Collapse aliases by hash, then hold out whole user-identified cases or dives."""
    by_video = defaultdict(list)
    for sample in gallery.samples.values():
        by_video[sample["sha256"]].append(sample)
    sources = {}
    for sha, items in by_video.items():
        site = Path(items[0]["path"]).parent.as_posix().split("/")[0]
        record = metadata[sha] if metadata is not None else {"group": sha, "site": site}
        if not record["group"] or not record["site"]:
            raise ValueError("Supply a nonempty group and site for each source")
        sources[sha] = {"group": record["group"], "site": record["site"], "path": items[0]["path"]}
    dev = {sources[gallery.samples[q["target"]]["sha256"]]["group"] for q in gallery.queries}
    excluded = {sources[sha]["group"] for sha in refs}
    if metadata:
        excluded.update(sources[k]["group"] for k in sources if metadata[k].get("reference", False))
    if dev & excluded:
        raise ValueError("Reference source group overlaps development targets")
    sites = {s["group"]: s["site"] for s in sources.values()}
    free = stratified({k: v for k, v in sites.items() if k not in dev | excluded})
    test = set(free[:count])
    # Reserve the rest for reviewable prompt proposals. The gallery itself is never reduced in replay.
    queue = []
    for group in free[:count]:
        sha = min((v for v, s in sources.items() if s["group"] == group), key=lambda v: digest([SEED, v]))
        queue.extend(sorted(by_video[sha], key=lambda x: digest([SEED, x["id"]]))[:2])
    for s in sources.values():
        group = s["group"]
        s["role"] = "development" if group in dev else "test" if group in test else "reference"
    return {
        "seed": SEED,
        "inputs": gallery.inputs,
        "reviewed_groups": metadata is not None,
        "sources": sources,
        "queue": queue,
        "screen_groups": sorted(dev | set(free[count : count + 50])),
    }


def prepare_split(gallery, directory, selections, metadata):
    references = set()
    unavailable = []
    for selection in selections:
        try:
            references.update(verify_selection(gallery, selection))
        except FileNotFoundError as exc:
            unavailable.append(str(exc.filename))
    split = split_sources(gallery, references, metadata)
    if unavailable:
        # Numeric replay can still proceed. Never expose an unverified holdout to prompt selection.
        split["missing_prompt_files"] = unavailable
        split["queue"] = []
        split["reviewed_groups"] = False
    freeze(directory / "split.json", split)
    example = directory / "groups.example.json"
    if not example.exists():
        save(
            example,
            {
                k: {"group": v["group"], "site": v["site"], "reference": k in references}
                for k, v in split["sources"].items()
            },
        )
    return split


def inventory(videos, split, directory):
    """Hash all media in the authorized root, recording aliases and out-of-gallery files."""
    seen = defaultdict(list)
    for path in sorted(videos.rglob("*")):
        if path.is_file() and path.suffix.lower() in {
            ".mp4",
            ".mkv",
            ".mov",
            ".avi",
            ".webm",
            ".mpeg",
            ".m4v",
        }:
            seen[sha256(path)].append(path.relative_to(videos).as_posix())
    save(directory / "inventory.json", dict(seen))
    for sha, info in split["sources"].items():
        if info["path"] not in seen[sha]:
            raise ValueError(f"Missing or changed video {info['path']}")


def review(gallery, split, videos, directory):
    if not videos or not videos.is_dir() or not gallery.labels:
        raise ValueError("Review needs the collection's video root and text vocabulary")
    if not split["queue"]:
        raise ValueError("No independent sources available for review")
    inventory(videos, split, directory)
    root = directory / "review"
    root.mkdir(exist_ok=True)
    for i, sample in enumerate(split["queue"]):
        path = root / f"{i}.png"
        frame = decode(videos, sample)
        frame.save(path)
    page = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    payload = json.dumps({"queue": split["queue"], "labels": gallery.labels, "split": digest(split)})
    (root / "index.html").write_text(
        page.replace("{{DATA}}", payload.replace("<", "\\u003c")), encoding="utf-8"
    )

    variants = [
        v
        for v in ("text", "supplied")
        if (gallery.experiment / "runs" / f"{gallery.dataset}-{v}" / "predictions.jsonl").exists()
    ]
    allowed = {k for k, s in split["sources"].items() if s["role"] == "reference"}
    if variants and allowed:
        groups = {k: s["group"] for k, s in split["sources"].items()}
        pool = propose(
            gallery.experiment, gallery.dataset, gallery.labels, variants, 9, allowed=allowed, groups=groups
        )
        export(gallery, pool, split, videos, directory / "proposals")
        return directory / "proposals/review.html"
    return None


def export(gallery, classes, split, videos, folder):
    if set(classes) != set(gallery.labels):
        raise ValueError("Review all classes")
    selected = {}
    for examples in classes.values():
        used = set()
        for item in examples:
            row = gallery.samples[item["id"]]
            src = split["sources"][row["sha256"]]
            if src["role"] != "reference" or src["group"] in used:
                raise ValueError("Select distinct reference groups per class")
            used.add(src["group"])
            selected[item["id"]] = row
    folder.mkdir(parents=True, exist_ok=True)
    selection = {"manifest_sha256": gallery.inputs["manifest"], "classes": classes}
    freeze(folder / "selection.json", selection)
    if (folder / "checksums.json").is_file():
        for filename, checksum in read(folder / "checksums.json").items():
            if sha256(folder / filename) != checksum:
                raise ValueError(f"Changed reference {filename}")
        return
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        save(stage / "selection.json", selection)
        _export(stage, gallery.dataset, classes, selected, videos)
        review = stage / "review.html"
        html = review.read_text(encoding="utf-8")
        html = html.replace(
            "Save edits as <code>selection.json</code> in the parent folder\nand rerun <code>prepare_context_prompts.py</code>.",
            "Keep three per class. Save as <code>reviewed.json</code> in the parent folder.",
        )
        review.write_text(html, encoding="utf-8")
        files = {p.relative_to(stage).as_posix(): sha256(p) for p in stage.rglob("*") if p.is_file()}
        for name in files:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (stage / name).replace(folder / name)
        save(folder / "checksums.json", files)


def reviewed_queries(data, gallery, split):
    if not split["reviewed_groups"] or data.get("split") != digest(split):
        raise ValueError("Final evaluation requires checked source groups and the frozen review queue")
    from ..ranking import validate

    queries = data["queries"]
    allowed = {r["id"] for r in split["queue"]}
    if not queries or len({q["target"] for q in queries}) != len(queries):
        raise ValueError("Review at least one unique frame")
    if len({q["name"] for q in queries}) != len(queries):
        raise ValueError("Use unique query names")
    for q in queries:
        validate(q)
        if q["target"] not in allowed or any(p["label"] not in gallery.labels for p in q["pins"]):
            raise ValueError("Unrecognized target or label")
    return queries
