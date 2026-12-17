"""Screen contextual prompts with one ordered decode stream and restartable CUDA groups."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import batched
from time import perf_counter

import numpy as np

from ..connectors import load
from ..dataset import read, save, write_manifest
from ..prompt_mix import mix
from ..samples import decode, sha256
from .evaluation import FIXED, evaluate
from .extraction import runtime
from .inputs import SEED, digest, predictions, verify_selection
from .pipeline import measured
from .prototypes import blend, canonical, encode
from .reports import quality, report
from .review import freeze, stratified


def screen_samples(gallery, split, limit=50):
    """Keep all query videos and sample other eligible groups in site-stratified rounds."""
    sources = split["sources"]
    chosen = {gallery.samples[q["target"]]["sha256"] for q in gallery.queries}
    if any(sources[h]["role"] != "development" for h in chosen):
        raise ValueError("Invalid development split")
    buckets = defaultdict(list)
    for sha, item in sources.items():
        if item["group"] in split["screen_groups"] and sha not in chosen and item["role"] != "test":
            buckets[item["group"]].append(sha)
    order = stratified({g: sources[v[0]]["site"] for g, v in buckets.items()})
    for items in buckets.values():
        items.sort(key=lambda h: digest([SEED, h]))
    for i in range(max(map(len, buckets.values()), default=0)):
        for g in order:
            if i < len(buckets[g]) and limit:
                chosen.add(buckets[g][i])
                limit -= 1
    return [r for r in gallery.samples.values() if r["sha256"] in chosen]


def ordered_decode(videos, samples, workers):
    """Bound decoded frames in memory, with exactly the baseline FFmpeg seek and RGB conversion."""

    def one(row):
        start = perf_counter()
        image = decode(videos, row)
        return row, image, perf_counter() - start

    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for row in samples:
            queue.append(pool.submit(one, row))
            if len(queue) == workers * 2:
                yield queue.popleft().result()
        for task in queue:
            yield task.result()


def group_read(path, samples):
    receipt = path.with_suffix(".sha256")
    if not receipt.exists():
        return None
    if not path.exists() or sha256(path) != read(receipt)["hash"]:
        raise ValueError(f"Changed checkpoint {path}")
    data = read(path)
    if [r["sample"] for r in data] != samples:
        raise ValueError("Changed sample order")
    return data


def group_write(path, records):
    save(path, records)
    save(path.with_suffix(".sha256"), {"hash": sha256(path)})


def setup(root, gallery, model, selection):
    folder = gallery.workspace / "prompts" / gallery.experiment.name / selection
    text = gallery.workspace / "templates" / f"{gallery.dataset}-text.npz"
    visual = folder / f"{gallery.dataset}-context.npz"
    examples = encode(folder, gallery.dataset, "context", root, model, "cuda", runtime())
    control = mix(text, visual, 25)
    reconstructed = blend(text, examples, 25, 1)[0]
    if list(control["names"]) != reconstructed["names"] or not np.allclose(
        control["embeddings"], reconstructed["embeddings"], atol=1e-5
    ):
        raise ValueError("Per-reference mean differs from the saved visual endpoint")
    prompts = {f"context-{p}": (mix(text, visual, p), None, 0.05) for p in (10, 15, 35)}
    for count in (2, 3):
        archive, mapping = blend(text, examples, 25, count)
        prompts[f"context-25-k{count}"] = archive, mapping, 0.05
    if gallery.dataset == "lhe":
        prompts["context-25-low"] = control, None, 0.01
    configs = {}
    for name, (archive, mapping, floor) in prompts.items():
        path = root / name
        path.mkdir(exist_ok=True)
        temp = path / "pending.npz"
        np.savez(temp, **archive)
        key = sha256(temp)
        dest = path / f"{name}.npz"
        if dest.exists() and sha256(dest) != key:
            raise ValueError("Prompt content changed. Use a fresh output folder.")
        temp.replace(dest)
        options = {
            "template_folder": str(path),
            "template_name": name,
            "model_name": str(model),
            "preferred_device": "cuda",
            "force_device": True,
            "image_size": 640,
            "batch_size": 1,
            "confidence": floor,
            "embedding_mode": "use-embedding-if-exists",
        }
        configs[name] = {"options": options, "mapping": mapping, "sha256": key}
    return configs


def extract_groups(samples, configs, videos, root, stage, workers, log):
    import torch

    batches = list(batched(samples, 96))
    active = {}
    pending = []
    for i, batch in enumerate(batches):
        missing = []
        for name in configs:
            path = root / name / f"{stage}-{i:04}.json"
            if group_read(path, list(batch)) is None:
                missing.append(name)
        if missing:
            pending.append((i, batch, missing))
    if not pending:
        return

    start = perf_counter()
    stream = ordered_decode(videos, (r for _, batch, _ in pending for r in batch), workers)
    processed = 0
    for i, batch, missing in pending:
        records = {name: [] for name in missing}
        for row in batch:
            sample, image, elapsed = next(stream)
            if sample != row:
                raise ValueError("Mismatched decode order")
            with image:
                for name in missing:
                    cfg = configs[name]
                    if name not in active:
                        info, infer = load("yoloe", "video", cfg["options"])
                        if not str(info.device).startswith("cuda"):
                            raise RuntimeError("CUDA required")
                        infer([image])
                        torch.cuda.synchronize()
                        active[name] = infer
                    torch.cuda.reset_peak_memory_stats()
                    before = perf_counter()
                    raw = active[name]([image])[0]
                    torch.cuda.synchronize()
                    inference = perf_counter() - before
                    post = perf_counter()
                    result = asdict(raw)
                    original = len(result["detections"])
                    if cfg["mapping"]:
                        result["detections"] = canonical(result["detections"], cfg["mapping"])
                    records[name].append(
                        {
                            "sample": row,
                            "result": result,
                            "raw_count": original,
                            "decode_s": elapsed,
                            "inference_s": inference,
                            "postprocess_s": perf_counter() - post,
                            "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                        }
                    )
            processed += 1
        for name in missing:
            group_write(root / name / f"{stage}-{i:04}.json", records[name])
        wall = perf_counter() - start
        log(
            f"{stage} group {i + 1}/{len(batches)} · {processed} new frames · {processed / wall:.2f} frames/s"
        )
    next(stream, None)


def merge(root, gallery, name, screen, rest, full):
    path = root / name
    destination = path / ("full" if full else "screen")
    destination.mkdir(exist_ok=True)
    records = {}
    for stage, samples in [("screen", screen), ("rest", rest if full else [])]:
        for i, batch in enumerate(batched(samples, 96)):
            for item in group_read(path / f"{stage}-{i:04}.json", list(batch)):
                records[item["sample"]["id"]] = item
    if set(records) != set(gallery.samples):
        raise ValueError("Incomplete gallery")
    receipt = destination / "receipt.json"
    if receipt.exists():
        if any(sha256(destination / k) != v for k, v in read(receipt).items()):
            raise ValueError("Changed merged predictions")
        return destination
    summary = {k: sum(r[k] for r in records.values()) for k in ("decode_s", "inference_s", "postprocess_s")}
    summary.update(
        samples=len(records),
        peak_cuda_bytes=max(r["peak_cuda_bytes"] for r in records.values()),
        suppressed=sum(r["raw_count"] - len(r["result"]["detections"]) for r in records.values()),
    )
    save(destination / "summary.json", summary)
    write_manifest(
        destination / "predictions.jsonl",
        (dict(**row, result=records[k]["result"]) for k, row in gallery.samples.items()),
    )
    save(receipt, {k: sha256(destination / k) for k in ("predictions.jsonl", "summary.json")})
    return destination


def run(gallery, split, videos, model, root, workers, promote, log):
    from ..samples import read_manifest

    if not 1 <= workers <= 32:
        raise ValueError("Use 1 to 32 decode workers")
    root.mkdir(parents=True, exist_ok=True)
    sources = {name: (path, sid) for name, path, sid in gallery.variants()}
    selection = sources["context-25"][1]
    refs = verify_selection(gallery, selection)
    if split["inputs"] != gallery.inputs or any(split["sources"][h]["role"] != "reference" for h in refs):
        raise ValueError("Split or references differ")
    if sha256(model) != gallery.plan["model_sha256"]:
        raise ValueError("Changed model")
    screen = screen_samples(gallery, split)
    subset = {r["id"]: r for r in screen}
    rest = [row for key, row in gallery.samples.items() if key not in subset]
    reduced = replace(gallery, samples=subset)
    freeze(root / "screen.json", screen)
    freeze(root / "split.json", split)
    manifest = root / "check.jsonl"
    write_manifest(manifest, list(gallery.samples.values()) if promote else screen)
    read_manifest(manifest, videos)
    configs = setup(root, gallery, model, selection)
    freeze(
        root / "config.json",
        {
            "runtime": runtime(),
            "selection": selection,
            "model": sha256(model),
            "split": digest(split),
            "configs": configs,
            "decode_workers": workers,
        },
    )
    log(f"{gallery.dataset} screening {len(configs)} prompts on {len(screen)} frames")
    extract_groups(screen, configs, videos, root, "screen", workers, log)
    results = defaultdict(list)
    for name in ["text", "supplied", "matched-crop-25", "context-25", "context-50", *configs]:
        if name in configs:
            directory = merge(root, reduced, name, screen, rest, False)
            frames, hashes, stats = measured(directory, reduced, results, name)
        else:
            frames, hashes, stats, _, _ = predictions(gallery, name, *sources[name])
            frames = {k: v for k, v in frames.items() if k in subset}
            hashes = dict(hashes, subset=digest(screen))
            stats = dict.fromkeys(stats.keys() | {"eligible_targets"})
        setting = replace(FIXED, confidence=0.01) if name.endswith("-low") else FIXED
        evaluate(
            reduced,
            name,
            frames,
            hashes,
            [],
            root,
            split,
            results,
            stats,
            controls={"fixed": setting},
            tune=False,
        )
    report(
        root,
        reduced,
        results,
        [
            (
                "Shared decode. Screen CUDA peaks include all resident prompts. "
                "The low-floor diagnostic uses 0.01 for extraction and ranking."
            )
        ],
        stage="screen",
    )
    winner = max(
        (r for r in results["comparison"] if r["variant"] in configs and not r["variant"].endswith("-low")),
        key=quality,
    )["variant"]
    chosen = [winner] + (["context-25-low"] if "context-25-low" in configs else [])
    freeze(root / "promote.json", chosen)
    log(f"{gallery.dataset} screen winner among fresh prompts {winner}")
    if promote:
        for name in chosen:
            log(f"{gallery.dataset} completing {name} with {len(rest)} remaining frames")
            extract_groups(rest, {name: configs[name]}, videos, root, "rest", workers, log)
            merge(root, gallery, name, screen, rest, True)
            log(f"{gallery.dataset} verified {len(gallery.samples)} predictions for {name}")
