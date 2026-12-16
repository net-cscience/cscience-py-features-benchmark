"""Compare measurements made on the same inputs."""

import csv
import json
from pathlib import Path


def summaries(runs: list[Path]):
    if len({path.name for path in runs}) != len(runs):
        raise ValueError("Run directories must have distinct names")
    manifest = None
    for path in runs:
        info = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        if manifest is None:
            manifest = info["manifest_sha256"]
        if info["manifest_sha256"] != manifest:
            raise ValueError("Compare only runs with the same manifest")
        yield path, info


def predictions(path: Path, expected: int):
    with (path / "predictions.jsonl").open(encoding="utf-8") as file:
        count = 0
        for row in map(json.loads, file):
            count += 1
            yield row["id"], row["result"]
    if count != expected:
        raise ValueError(f"Incomplete predictions in {path}")


def detector_stats(path: Path, samples: int):
    large = near_full = almost_full = empty = boxes = 0
    for _, result in predictions(path, samples):
        detections = result["detections"]
        boxes += len(detections)
        empty += int(not detections)
        largest = max(
            ((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in (d["xyxy"] for d in detections)), default=0
        )
        area = largest / (result["width"] * result["height"])
        large += int(area >= 0.60)
        near_full += int(area >= 0.90)
        almost_full += int(area >= 0.95)
    return {
        "boxes": boxes,
        "empty_samples": empty,
        "samples_area_ge_60pct": large,
        "samples_area_ge_90pct": near_full,
        "samples_area_ge_95pct": almost_full,
    }


def compare(runs: list[Path], out: Path):
    rows = []
    for path, info in summaries(runs):
        fields = [
            "feature",
            "manifest_sha256",
            "samples",
            "batch_size",
            "repeat",
            "warmup",
            "initialization_s",
            "decode_s",
            "inference_s",
            "samples_per_s",
            "p50_batch_ms",
            "p95_batch_ms",
        ]
        row = {
            "run": path.name,
            "device": info["connector"]["device"],
            "model": info["connector"]["model_name"],
            **{key: info[key] for key in fields},
        }
        if info["feature"] == "yoloe":
            row.update(detector_stats(path, info["samples"]))
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs in {out}")
