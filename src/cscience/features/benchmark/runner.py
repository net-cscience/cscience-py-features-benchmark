"""Time connector calls on a verified manifest and retain sample-level results."""

import csv
import json
import math
import os
import platform
from collections import Counter
from dataclasses import asdict, is_dataclass
from itertools import groupby
from pathlib import Path
from time import perf_counter

from .connectors import installed, load, unpack
from .samples import decode, media_command, read_manifest, sha256


def serializable(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Unsupported result type {type(value)}")


def batches(rows, root, size):
    # Adjacent images with different resolutions cannot share a PilImageBatch.
    def inputs():
        for row in rows:
            start = perf_counter()
            data = decode(root, row)
            yield row, data, perf_counter() - start

    for _, group in groupby(inputs(), key=lambda item: getattr(item[1], "size", None)):
        batch = []
        for item in group:
            batch.append(item)
            if len(batch) == size:
                yield batch
                batch = []
        if batch:
            yield batch


def timing_summary(times, samples):
    ordered = sorted(times)
    return {
        "measured_samples": samples,
        "batches": len(times),
        "inference_s": sum(times),
        "samples_per_s": samples / sum(times),
        "p50_batch_ms": ordered[math.ceil(0.50 * len(times)) - 1] * 1000,
        "p95_batch_ms": ordered[math.ceil(0.95 * len(times)) - 1] * 1000,
    }


def fingerprints(info):
    config = info.configuration
    if "template_folder" not in config:
        return {}
    cache = Path(config["template_folder"]).expanduser() / (config["template_name"] + ".npz")
    files = {"templates": cache, "model": Path(info.model_name)}
    return {key: sha256(path) for key, path in files.items() if path.is_file()}


def run(
    feature: str,
    manifest: Path,
    root: Path,
    out: Path,
    config: Path | None = None,
    batch_size: int = 4,
    warmup: int = 1,
    repeat: int = 1,
    print_results: bool = False,
    *,
    loader=load,
):
    if min(batch_size, repeat) < 1 or warmup < 0:
        raise ValueError("Expected positive batch size and repeats, and nonnegative warm-up count")
    if out.exists():
        raise FileExistsError(f"Use a new run directory. {out} exists")
    rows = read_manifest(manifest, root)
    kind = rows[0]["kind"]
    options = json.loads(config.read_text(encoding="utf-8")) if config else {}
    if not isinstance(options, dict) or {"namespace", "mode", "config_path"} & options.keys():
        raise ValueError("Use a JSON object of feature settings without namespace, mode or config_path")
    start = perf_counter()
    info, infer = loader(feature, kind, options)
    init = perf_counter() - start
    cuda = str(info.device).startswith("cuda")
    if cuda:
        import torch

    def measure(inputs):
        if cuda:
            torch.cuda.synchronize(info.device)
        start = perf_counter()
        result = infer(inputs)
        if cuda:
            torch.cuda.synchronize(info.device)
        return result, perf_counter() - start

    out.mkdir(parents=True, exist_ok=False)
    times = []
    decoding = warmup_time = 0.0
    label_counts = Counter()
    empty = 0
    with (
        (out / "batches.csv").open("w", newline="", encoding="utf-8") as metrics,
        (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as predictions,
    ):
        writer = csv.writer(metrics)
        writer.writerow(["repeat", "batch", "first_id", "count", "decode_s", "inference_s"])
        for iteration in range(repeat):
            for number, batch in enumerate(batches(rows, root, batch_size)):
                data = [item[1] for item in batch]
                if iteration == number == 0:
                    for _ in range(warmup):
                        _, elapsed = measure(data)
                        warmup_time += elapsed
                raw, elapsed = measure(data)
                times.append(elapsed)
                seconds = sum(item[2] for item in batch)
                decoding += seconds
                writer.writerow([iteration + 1, number + 1, batch[0][0]["id"], len(batch), seconds, elapsed])
                results = unpack(feature, kind, raw, len(batch))
                if iteration:
                    continue
                for (row, _, _), result in zip(batch, results, strict=True):
                    if feature == "yoloe":
                        label_counts.update(d.label for d in result.detections)
                        empty += int(not result.detections)
                    record = {**row, "result": result}
                    line = json.dumps(record, default=serializable, allow_nan=False, ensure_ascii=False)
                    print(line, file=predictions)
                    if print_results:
                        print(line)
    packages = [
        "cscience-py-features-benchmark",
        "cscience-feature-api",
        f"cscience-feature-{feature}",
        "torch",
        "torchvision",
        "pillow",
        "numpy",
        "ultralytics",
        "pytesseract",
        "transformers",
        "open-clip-torch",
        "openai-whisper",
    ]
    summary = {
        "feature": feature,
        "kind": kind,
        "manifest_sha256": sha256(manifest),
        "file_sha256": fingerprints(info),
        "samples": len(rows),
        "sources": len({r["path"] for r in rows}),
        "batch_size": batch_size,
        "repeat": repeat,
        "warmup": warmup,
        "connector": asdict(info),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "threads": {k: os.getenv(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "versions": {pkg: ver for pkg in packages if (ver := installed(pkg))},
        "initialization_s": init,
        "decode_s": decoding,
        "warmup_s": warmup_time,
        **timing_summary(times, len(rows) * repeat),
    }
    if kind in {"video", "audio"}:
        summary["ffmpeg"] = media_command("ffmpeg", "-version").decode(errors="replace").splitlines()[0]
    if cuda:
        summary["gpu"] = torch.cuda.get_device_name(info.device)
    if feature == "yoloe":
        summary.update(detections_by_label=dict(label_counts), empty_samples=empty)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, default=serializable, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"{out}  {len(rows)} samples  {summary['samples_per_s']:.2f} samples/s  "
        f"p95 batch {summary['p95_batch_ms']:.1f} ms"
    )
    if feature == "yoloe":
        print(f"{empty} empty samples  {dict(label_counts)}")
    return summary
