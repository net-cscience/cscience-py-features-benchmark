"""Replay known-item canvas queries using saved YOLOE detections."""

import csv
import json
from math import exp
from pathlib import Path
from statistics import mean

from scipy.optimize import linear_sum_assignment

from .report import predictions, summaries

RULES = ("iou", "center", "resized")


def validate(query):
    if not query["pins"]:
        raise ValueError(f"No pins in {query['name']}")
    for pin in query["pins"]:
        if not pin["label"] or not (0 <= pin["x"] <= 1 and 0 <= pin["y"] <= 1):
            raise ValueError(f"Invalid pin in {query['name']}")
        if ("width" in pin) != ("height" in pin):
            raise ValueError("Supply both width and height for a resized pin")
        if "width" in pin and not (0 < pin["width"] <= 1 and 0 < pin["height"] <= 1):
            raise ValueError("Use normalized positive pin dimensions")


def similarity(pin, detection, width, height, rule):
    if pin["label"] != detection["label"]:
        return 0.0
    left, top, right, bottom = detection["xyxy"]
    left, top, right, bottom = left / width, top / height, right / width, bottom / height
    x, y = pin["x"], pin["y"]
    if rule == "center":
        d2 = ((left + right) / 2 - x) ** 2 + ((top + bottom) / 2 - y) ** 2
        return exp(-d2 / (2 * 0.10**2)) if d2 <= 0.30**2 else 0.0

    w, h = (pin.get("width", 0.25), pin.get("height", 0.25)) if rule == "resized" else (0.25, 0.25)
    x0, x1 = max(0, x - w / 2), min(1, x + w / 2)
    y0, y1 = max(0, y - h / 2), min(1, y + h / 2)
    dx = max(0, min(x1, right) - max(x0, left))
    dy = max(0, min(y1, bottom) - max(y0, top))
    union = (x1 - x0) * (y1 - y0) + (right - left) * (bottom - top) - dx * dy
    return dx * dy / union if union > 0 else 0.0


def score(pins, result, rule, confidence=0.0):
    """Require an assignment of every pin to a different positive-scoring detection."""
    boxes = [d for d in result["detections"] if d["confidence"] >= confidence]
    if len(boxes) < len(pins):
        return 0.0
    scores = [
        [d["confidence"] * similarity(pin, d, result["width"], result["height"], rule) for d in boxes]
        for pin in pins
    ]
    # A forbidden edge must cost more than the total gain of all valid matches.
    costs = [[-s if s > 0 else len(pins) + 1 for s in row] for row in scores]
    rows, cols = linear_sum_assignment(costs)
    best = [scores[i][j] for i, j in zip(rows, cols, strict=True)]
    return mean(best) if all(best) else 0.0


def ordered(query, frames, rule="center", confidence=0.05):
    """Keep complete matches, breaking score ties by sample ID."""
    validate(query)
    scores = {key: score(query["pins"], result, rule, confidence) for key, result in frames.items()}
    return sorted(
        ((key, value) for key, value in scores.items() if value > 0), key=lambda pair: (-pair[1], pair[0])
    )


def evaluate(query, results, rule, confidence):
    target = query["target"]
    if target not in results:
        raise ValueError(f"Unknown target ID {target}")
    matches = ordered(query, results, rule, confidence)
    rank = next((i for i, (key, _) in enumerate(matches, 1) if key == target), None)
    return {
        "query": query["name"],
        "target": target,
        "rank": rank,
        "score": matches[rank - 1][1] if rank else 0.0,
        "candidates": len(matches),
        "best_id": matches[0][0] if matches else None,
        "best_score": matches[0][1] if matches else 0.0,
    }


def penalize(result, bounds, threshold):
    """Apply the feature's area penalty to the saved pixel boxes without running inference."""
    start, end = bounds
    boxes = []
    for detection in result["detections"]:
        left, top, right, bottom = detection["xyxy"]
        area = (right - left) * (bottom - top) / (result["width"] * result["height"])
        weight = 1 - min(1.0, max(0.0, (area - start) / (end - start)))
        value = weight * detection["confidence"]
        if weight > 0 and value >= threshold:
            boxes.append({**detection, "confidence": value})
    return {**result, "detections": boxes}


def rank(runs: list[Path], queries: Path, out: Path, confidence: float = 0.0, area_penalty=None):
    questions = json.loads(queries.read_text(encoding="utf-8"))
    if not questions or len({q["name"] for q in questions}) != len(questions):
        raise ValueError("Expected a nonempty list of uniquely named queries")
    if not 0 <= confidence <= 1:
        raise ValueError("Expected confidence in [0, 1]")
    if area_penalty and not 0 <= area_penalty[0] < area_penalty[1] <= 1:
        raise ValueError("Expected 0 <= area start < end <= 1")
    for query in questions:
        validate(query)
    details, totals = [], []
    for path, metadata in summaries(runs):
        if metadata["feature"] != "yoloe":
            raise ValueError("Canvas evaluation requires YOLOE predictions")
        results = dict(predictions(path, metadata["samples"]))
        if len(results) != metadata["samples"]:
            raise ValueError(f"Incomplete predictions in {path}")
        config = metadata["connector"]["configuration"]
        if area_penalty:
            if config.get("area_penalty"):
                raise ValueError(f"Area penalty already applied to {path}")
            results = {
                key: penalize(value, area_penalty, config["confidence"]) for key, value in results.items()
            }
        for rule in RULES:
            rows = [evaluate(q, results, rule, confidence) for q in questions]
            ranks = [row["rank"] for row in rows]
            hits = [r for r in ranks if r]
            metrics = {
                "queries": len(ranks),
                "misses": len(ranks) - len(hits),
                "hit_at_1": ranks.count(1) / len(ranks),
                "hit_at_5": sum(r <= 5 for r in hits) / len(ranks),
                "mrr": sum(1 / r for r in hits) / len(ranks),
            }
            setting = {
                "run": path.name,
                "rule": rule,
                "min_confidence": max(config["confidence"], confidence),
                "area_penalty": area_penalty or config.get("area_penalty"),
            }
            totals.append({**setting, **metrics})
            details.extend({**setting, **row} for row in rows)
            print(
                f"{path.name:20} {rule:8} Hit@5 {metrics['hit_at_5']:.3f}  "
                f"MRR {metrics['mrr']:.3f}  misses {metrics['misses']}/{len(ranks)}"
            )
    out.mkdir(parents=True, exist_ok=False)
    for filename, data in [("metrics.csv", totals), ("ranks.csv", details)]:
        with (out / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
