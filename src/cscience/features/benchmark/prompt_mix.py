"""Optional fresh inference with a controlled visual share for a fixed text cache."""

import hashlib
import json
import shutil
from functools import cache
from pathlib import Path

import numpy as np

from .dataset import read, resolve_weights, run_worker, save, saved_plan
from .samples import sha256


def unit(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms < 1e-7).any():
        raise ValueError("Invalid or cancelling prompt vectors")
    return vectors / norms


def mix(text, visual, percent):
    """Align classes by name, normalize both modalities and normalize the weighted mean."""
    with np.load(text, allow_pickle=False) as t, np.load(visual, allow_pickle=False) as v:
        names, labels = t["names"].tolist(), v["names"].tolist()
        a, b = t["embeddings"], v["embeddings"]
        if (
            t["model"].item() != v["model"].item()
            or not names
            or len(set(names)) != len(names)
            or sorted(names) != sorted(labels)
            or a.ndim != 3
            or a.shape[:2] != (1, len(names))
            or a.shape != b.shape
        ):
            raise ValueError("Use matching model, class names and dimensions in both caches")
        fraction = percent / 100
        ordered = b[:, [labels.index(label) for label in names]]
        combined = unit((1 - fraction) * unit(a) + fraction * unit(ordered))
        return {"names": t["names"], "model": t["model"], "embeddings": combined}


def visual_cache(folder, dataset, model_path, device, source="visual"):
    name = f"{dataset}-{source}"
    cache = folder / f"{name}.npz"
    if cache.is_file():
        return cache
    manifest = folder / f"templates-{name}.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Provide an image-only cache {cache} or visual manifest {manifest}")
    prompts = read(manifest)
    if prompts.get("text") or not (prompts.get("images") or prompts.get("regions")):
        raise ValueError(f"Use only image prompts in {manifest}")
    try:
        import torch
        from cscience.features.yoloe.prompt_embeddings import prepare_model
        from cscience.features.yoloe.yoloe_config import YoloeConfig
    except ModuleNotFoundError as exc:
        raise ValueError("Install the yoloe extra to encode visual prompts") from exc
    config = YoloeConfig.load_defaults(
        overrides={
            "template_name": name,
            "template_folder": str(folder),
            "model_name": str(model_path()),
            "embedding_mode": "use-embedding-if-exists",
            "image_size": 640,
        }
    )
    prepare_model(config, torch.device(device))
    return cache


def mixed_run(workspace, experiment, dataset, percent, model=None, source="visual"):
    """Reuse the dataset worker in a separate workspace. Each blend has its own resumable groups."""
    plan = saved_plan(experiment)
    base = read(experiment / "runs" / f"{dataset}-text" / "summary.json")
    device = base["connector"]["device"]
    config = base["connector"]["configuration"]
    if config["image_size"] != 640 or config["confidence"] != 0.05 or device not in {"cuda", "cpu"}:
        raise ValueError("Use the standard dataset runner's 640 px, 0.05 confidence text baseline")
    folder = workspace / "templates"
    text = folder / f"{dataset}-text.npz"
    if sha256(text) != plan["templates"][text.stem]:
        raise ValueError(f"Text cache differs from the dataset plan in {experiment}")

    @cache
    def model_path():
        # The inference worker changes directory. Cached replays need no model at all.
        return resolve_weights(plan, workspace=workspace, model=model).resolve()

    if source in ("matched-crop", "context"):
        from .context_prompts import context_folder

        folder = context_folder(workspace, experiment, dataset)
    elif source != "visual":
        raise ValueError(f"Unknown visual prompt source {source!r}")
    visual = visual_cache(folder, dataset, model_path, device, source)
    blend = mix(text, visual, percent)
    # Keep group checkpoints separate when an endpoint, model or manifest changes.
    identity = {"plan": plan, "visual_sha256": sha256(visual), "percent": percent, "device": device}
    if source != "visual":
        identity.update(prompt_source=source, selection=folder.name)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    out = workspace / "mixes" / experiment.name / f"{source}-{percent}-{key}"
    archive = out / "templates" / f"{dataset}.npz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    temp = archive.with_suffix(".tmp.npz")
    np.savez(temp, **blend)
    temp.replace(archive)
    manifest = out / "manifests" / f"{dataset}.jsonl"
    manifest.parent.mkdir(exist_ok=True)
    shutil.copyfile(experiment / "manifests" / manifest.name, manifest)
    run = out / "runs" / f"{dataset}-supplied"
    if not run.exists():
        if not Path(plan["videos"]).is_dir():
            raise FileNotFoundError(f"Missing original video folder {plan['videos']}")
        save(
            out / "plan.json",
            {
                **plan,
                "model": str(model_path()),
                "device": device,
                "templates": {dataset: sha256(archive)},
                "mix": identity,
            },
        )
        run_worker(out, out, "supplied")
    info = read(run / "summary.json")
    if info["file_sha256"] != {"model": plan["model_sha256"], "templates": sha256(archive)}:
        raise ValueError(f"Blend or model mismatch in {run}")
    return run
