"""Replay canvas placements against normalized YOLOE detections without inference."""

from collections import Counter
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Setting:
    rule: str
    sigma: float | None
    power: float
    aggregation: str
    confidence: float
    penalty: tuple[float, float] | None


def grid(sigmas, powers, thresholds, penalties, multiple):
    """Cross the applicable parameters only. Ignore aggregation for single-pin collections."""
    geometries = [("iou", None), ("center", 0.10), ("resized", None)]
    geometries.extend(("position_size", sigma) for sigma in sigmas)
    methods = ("mean", "geometric") if multiple else ("mean",)
    return [
        Setting(rule, sigma, power, method, threshold, penalty)
        for (rule, sigma), power, method, threshold, penalty in product(
            geometries, powers, methods, thresholds, penalties
        )
    ]


def placements(queries, scenarios, trials, seed):
    """Reuse identical uniforms across variants and error levels, as in the scoring notebook."""
    rng = np.random.default_rng(seed)
    for q in queries:
        pins = np.asarray(
            [[p["x"], p["y"], p.get("width", 0.25), p.get("height", 0.25)] for p in q["pins"]],
            dtype=float,
        )
        noise = rng.uniform(-1, 1, size=(trials, *pins.shape))
        yield [
            pins[None, :, :]
            if (shift, scale) == (0, 0)
            else np.clip(
                pins + noise * np.column_stack((np.full_like(pins[:, :2], shift), pins[:, 2:] * scale)), 0, 1
            )
            for shift, scale in scenarios
        ]


def normalized(result, wanted):
    """Keep only labels that can participate in this study."""
    width, height = result["width"], result["height"]
    if width <= 0 or height <= 0:
        raise ValueError("Expected positive frame dimensions")
    found = {}
    for b in result["detections"]:
        label = b["label"]
        if label in wanted:
            lft, top, right, bot = b["xyxy"]
            if not (0 <= lft < right <= width and 0 <= top < bot <= height and 0 <= b["confidence"] <= 1):
                raise ValueError(f"Invalid box or confidence for {label}")
            found.setdefault(label, []).append(
                (lft / width, top / height, right / width, bot / height, b["confidence"])
            )
    return found


class Candidates:
    """Pack relevant detections by frame, keeping sample-ID order for deterministic ties."""

    def __init__(self, frames, query):
        self.labels = [p["label"] for p in query["pins"]]
        counts = Counter(self.labels)
        self.target = None
        self.offsets = []
        boxes = []
        labels = []
        for key in sorted(frames):
            found = frames[key]
            if any(len(found.get(label, ())) < n for label, n in counts.items()):
                continue
            if key == query["target"]:
                self.target = len(self.offsets)
            self.offsets.append(len(boxes))
            for label in counts:
                boxes.extend(found[label])
                labels.extend([label] * len(found[label]))
        self.offsets = np.asarray(self.offsets, dtype=np.intp)
        self.boxes = np.asarray(boxes, dtype=float).reshape(-1, 5).T
        self.matches = [np.asarray(labels) == label for label in self.labels]
        self.ends = np.r_[self.offsets[1:], len(boxes)]

    def assignments(self):
        """Enumerate small canvases once. Use linear assignment for large or crowded cases."""
        counts = self.ends - self.offsets
        if len(self.labels) == 1:
            return np.arange(len(self.boxes[0]))[None, :], np.repeat(np.arange(len(counts)), counts)
        if len(self.labels) > 2 or counts @ (counts - 1) > 200_000:
            return None
        pairs = np.asarray(
            [
                (a, b)
                for start, end in zip(self.offsets, self.ends, strict=True)
                for a, b in permutations(range(start, end), 2)
                if self.matches[0][a] and self.matches[1][b]
            ]
        ).T
        return pairs, np.searchsorted(self.ends, pairs[0], side="right")

    def best(self, values, geometric):
        # The general assignment problem for larger canvases. Zero edges are forbidden.
        scores = np.zeros((len(values[0]), len(self.offsets)))
        for j, (start, end) in enumerate(zip(self.offsets, self.ends, strict=True)):
            for i, matrix in enumerate(np.stack([a[:, start:end] for a in values], axis=1)):
                if not np.all(matrix.any(axis=1)):
                    continue
                weight = np.log(np.maximum(matrix, np.finfo(float).tiny)) if geometric else matrix
                try:
                    rows, cols = linear_sum_assignment(np.where(matrix > 0, -weight, np.inf))
                except ValueError:  # No complete assignment.
                    continue
                scores[i, j] = np.exp(weight[rows, cols].mean()) if geometric else weight[rows, cols].mean()
        return scores

    def ranks(self, values, geometric):
        scores = self.best(values, geometric)
        target = scores[:, self.target, None]
        better = np.count_nonzero(scores > target, axis=1)
        ties = np.count_nonzero(scores[:, : self.target] == target, axis=1)
        return np.where(target.ravel() > 0, 1 + better + ties, 0)


def geometry(boxes, pins, rule, sigma):
    x0, y0, x1, y1, _ = boxes
    x, y, w, h = pins.T[:, :, None]
    bw, bh = x1 - x0, y1 - y0
    if rule in ("position_size", "center", "size_relaxed", "size_strict"):
        dist2 = ((x0 + x1) / 2 - x) ** 2 + ((y0 + y1) / 2 - y) ** 2
        location = np.exp(-dist2 / (2 * sigma**2)) * (dist2 <= 0.30**2)
        if rule == "center":
            return location
        common = np.minimum(w, bw) * np.minimum(h, bh)
        size = common / (w * h + bw * bh - common)
        if rule == "size_relaxed":
            size = np.sqrt(size)
        elif rule == "size_strict":
            size = size**2
        return size * location
    if rule == "iou":
        w = h = 0.25
    left, right = np.maximum(0, x - w / 2), np.minimum(1, x + w / 2)
    top, bottom = np.maximum(0, y - h / 2), np.minimum(1, y + h / 2)
    dx = np.maximum(0, np.minimum(x1, right) - np.maximum(x0, left))
    dy = np.maximum(0, np.minimum(y1, bottom) - np.maximum(y0, top))
    return dx * dy / ((right - left) * (bottom - top) + bw * bh - dx * dy)


def confidence_weights(boxes, setting):
    x0, y0, x1, y1, conf = boxes
    if setting.penalty:
        start, end = setting.penalty
        area = (x1 - x0) * (y1 - y0)
        conf = conf * (1 - np.clip((area - start) / (end - start), 0, 1))
    return np.where((conf >= setting.confidence) & (conf > 0), conf**setting.power, 0.0)


def assignment_ranks(values, owners, target):
    """Count distinct frames ahead of the best target assignment. Ties use sample ID order."""
    score = values[:, owners == target].max(axis=1, keepdims=True)
    # Only gather assignments that can beat a positive target. Owners are sorted within each trial.
    trial, column = np.nonzero((values >= score) & (score > 0))
    frame = owners[column]
    ahead = (frame < target) | (values[trial, column] > score[trial, 0])
    trial, frame = trial[ahead], frame[ahead]
    unique = (np.diff(trial, prepend=-1) != 0) | (np.diff(frame, prepend=-1) != 0)
    return (score[:, 0] > 0) + np.bincount(trial[unique], minlength=len(score))


def replay(frames, query, samples, settings):
    """Rank a query for every setting and paired trial. Zero is an ineligible target."""
    index = Candidates(frames, query)
    result = np.zeros((len(settings), len(samples)), dtype=np.int32)
    if index.target is None:
        return result
    assignments = index.assignments()
    rows = {}
    weights = {}
    for j, s in enumerate(settings):
        key = s.power, s.confidence, s.penalty
        if key not in weights:
            weights[key] = confidence_weights(index.boxes, s)
        rows.setdefault((s.rule, s.sigma), {}).setdefault(key, []).append(j)

    # Bound the trial-by-detection matrices. Reuse each geometry across confidence settings.
    columns = max(index.boxes.shape[1], len(assignments[1]) if assignments is not None else 0)
    batch = max(1, min(128, 500_000 // (len(index.labels) * columns)))
    for start in range(0, len(samples), batch):
        chunk = samples[start : start + batch]
        dest = result[:, start : start + batch]
        for (rule, sigma), groups in rows.items():
            sims = [
                geometry(index.boxes, chunk[:, i], rule, sigma) * mask for i, mask in enumerate(index.matches)
            ]
            if assignments is None:
                for key, group in groups.items():
                    values = [s * weights[key] for s in sims]
                    for j in group:
                        dest[j] = index.ranks(values, settings[j].aggregation == "geometric")
                continue

            # Omit assignments outside the reach of every placement in this chunk.
            choices, owners = assignments
            active = np.logical_and.reduce([s.any(axis=0)[c] for s, c in zip(sims, choices, strict=True)])
            owners, choices = owners[active], choices[:, active]
            if not np.any(owners == index.target):
                continue
            spatial = [s[:, c].copy() for s, c in zip(sims, choices, strict=True)]
            seen = {}
            for key, group in groups.items():
                w = weights[key][choices]
                # Several area penalties often have exactly the same effect for small objects.
                distinct = w.tobytes(), tuple(settings[j].aggregation for j in group)
                if distinct in seen:
                    dest[group] = dest[seen[distinct]]
                    continue
                seen[distinct] = group
                keep = (w > 0).all(axis=0)
                if not np.any(keep & (owners == index.target)):
                    continue
                a = spatial[0][:, keep] * w[0, keep]
                if len(spatial) == 1:
                    dest[group] = assignment_ranks(a, owners[keep], index.target)
                    continue
                b = spatial[1][:, keep] * w[1, keep]
                for j in group:
                    combined = (
                        a * b
                        if settings[j].aggregation == "geometric"
                        else np.where((a > 0) & (b > 0), a + b, 0)
                    )
                    dest[j] = assignment_ranks(combined, owners[keep], index.target)
    return result
