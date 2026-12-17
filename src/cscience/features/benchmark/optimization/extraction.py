"""Offline-only, isolated inference. Replay never calls this worker."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from ..connectors import installed
from ..dataset import DEFAULT_SHA256, measure, read, save, write_manifest
from ..samples import positions, read_manifest, sha256
from .inputs import digest, rows
from .prototypes import canonical
from .review import freeze


def runtime():
    packages = (
        "cscience-feature-api",
        "cscience-feature-yoloe",
        "torch",
        "torchvision",
        "ultralytics",
        "numpy",
        "pillow",
        "scipy",
        "cscience-py-features-benchmark",
    )
    modules = {}
    for name in ("api", "yoloe", "benchmark"):
        spec = importlib.util.find_spec("cscience.features." + name)
        if spec and spec.origin:
            root = Path(spec.origin).parent
            modules[name] = {
                "root": str(root),
                "code": digest({str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))}),
            }
    return {
        "python": sys.executable,
        "version": sys.version,
        "modules": modules,
        "versions": {k: installed(k) for k in packages},
    }


def device_for(device, full):
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if full and device != "cuda":
        raise ValueError("Full extraction requires CUDA. Use --mode replay for CPU ranking.")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        print("CUDA free/total bytes", torch.cuda.mem_get_info())
        if shutil.which("nvidia-smi"):
            subprocess.run(["nvidia-smi"], check=True)
    return device


def worker(directory):
    plan = read(directory / "plan.json")
    env = runtime()
    if env != plan["runtime"]:
        raise ValueError("Parent and worker environments differ")
    archive = directory / "templates" / "objects.npz"
    model = Path(plan["model"])
    if sha256(model) != DEFAULT_SHA256 or sha256(archive) != plan["templates"]:
        raise ValueError("Worker checkpoint or archive changed")
    manifest = directory / "samples.jsonl"
    if sha256(manifest) != plan["manifest"]:
        raise ValueError("Worker gallery changed")
    cfg = {
        "template_folder": str(archive.parent),
        "template_name": "objects",
        "embedding_mode": "use-embedding-if-exists",
        "model_name": str(model),
        "preferred_device": plan["device"],
        "force_device": True,
        "image_size": 640,
        "confidence": 0.05,
        "batch_size": 1,
    }
    run = directory / "runs" / "raw"
    if not run.exists():
        measure(
            directory,
            manifest,
            list(rows(manifest)),
            Path(plan["videos"]),
            "raw",
            cfg,
            100,
            1,
            verify_groups=True,
        )
    first = read(run / "summary.json")
    if (
        first["file_sha256"] != {"model": DEFAULT_SHA256, "templates": plan["templates"]}
        or first["manifest_sha256"] != plan["manifest"]
        or first["samples"] != plan["samples"]
    ):
        raise ValueError("Worker output differs from plan")
    if plan["device"] == "cuda":
        import torch

        first["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    mapping = plan["mapping"]

    def records():
        for ref, pred in zip(rows(manifest), rows(run / "predictions.jsonl"), strict=True):
            result = pred.pop("result")
            if ref != pred:
                raise ValueError("Worker sample order changed")
            if mapping:
                result["detections"] = canonical(result["detections"], mapping)
            yield dict(**ref, result=result)

    start = perf_counter()
    write_manifest(directory / "predictions.jsonl", records())
    first["postprocess_s"] = perf_counter() - start
    first["worker"] = env
    save(directory / "summary.json", first)
    save(
        directory / "receipt.json", {k: sha256(directory / k) for k in ("predictions.jsonl", "summary.json")}
    )


def extract(out, samples, videos, model, device, archive, mapping=None):
    if not videos or not videos.is_dir():
        raise FileNotFoundError("Supply the dataset video root")
    if not model or not model.is_file() or sha256(model) != DEFAULT_SHA256:
        raise ValueError("Supply the pinned yoloe-26x-seg.pt with --model")
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "pending.jsonl"
    write_manifest(manifest, samples)
    read_manifest(manifest, videos)
    temp = out / "pending.npz"
    if isinstance(archive, Path):
        shutil.copyfile(archive, temp)
    else:
        np.savez(temp, **archive)
    plan = {
        "manifest": sha256(manifest),
        "samples": len(samples),
        "model": str(model),
        "model_sha256": DEFAULT_SHA256,
        "templates": sha256(temp),
        "mapping": mapping,
        "device": device,
        "videos": str(videos),
        "runtime": runtime(),
        "image_size": 640,
        "confidence": 0.05,
    }
    directory = out / digest(plan)[:16]
    (directory / "templates").mkdir(parents=True, exist_ok=True)
    freeze(directory / "plan.json", plan)
    manifest.replace(directory / "samples.jsonl")
    temp.replace(directory / "templates" / "objects.npz")
    receipt = directory / "receipt.json"
    if not receipt.exists():
        with (directory / "worker.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-u", "-P", "-m", __name__, str(directory)],
                cwd=directory,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env={**os.environ, "YOLO_OFFLINE": "true"},
            )
    if read(receipt) != {k: sha256(directory / k) for k in ("predictions.jsonl", "summary.json")}:
        raise ValueError("Changed inference results")
    return directory


def smoke(gallery, videos, model, device, out):
    if not videos:
        raise FileNotFoundError("Supply the dataset video root")
    sample = gallery.samples[gallery.queries[0]["target"]]
    path = (videos / sample["path"]).resolve()
    if not path.is_relative_to(videos) or sha256(path) != sample["sha256"]:
        raise ValueError("Smoke video does not match manifest")
    times = [r["time_s"] for r in positions(path, "video", gallery.plan["frames"], 10)]
    if sample["time_s"] not in times:
        raise ValueError("Smoke timestamp does not match ffprobe")
    text = gallery.workspace / "templates" / f"{gallery.dataset}-text.npz"
    result = extract(out, [sample], videos, model, device, text)
    return read(result / "summary.json")


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
