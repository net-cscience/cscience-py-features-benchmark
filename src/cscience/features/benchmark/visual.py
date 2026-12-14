"""Visual explanations for the optional YOLOE placement notebook."""

import json
from copy import deepcopy
from html import escape
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .ranking import RULES, evaluate, ordered, validate
from .report import predictions, summaries
from .samples import decode, read_manifest, sha256

INK, MUTED, TEAL = "#102d44", "#49647a", "#057a79"
PIN, BOX = "#ffbd55", "#47fff0"


def example():
    """Use schematic boxes until the reader supplies benchmark results."""

    def box(x, y, confidence, label="fish"):
        return {"label": label, "confidence": confidence, "xyxy": [x - 65, y - 35, x + 65, y + 35]}

    def frame(*boxes):
        return {"width": 960, "height": 540, "detections": list(boxes)}

    full = {"label": "fish", "confidence": 0.9, "xyxy": [2, 4, 958, 536]}
    runs = {
        "baseline": {
            "A": frame(box(320, 300, 0.8, "shark"), full),
            "B": frame(box(260, 305, 0.6), box(705, 230, 0.5)),
            "C": frame(box(315, 285, 0.91)),
            "D": frame(full, box(176, 304, 0.46), box(627, 208, 0.56)),
            "E": frame(),
            "F": frame(box(295, 271, 0.73), box(700, 320, 0.75)),
        },
        "candidate": {
            "A": frame(box(325, 312, 0.88), box(645, 205, 0.82)),
            "B": frame(box(260, 305, 0.6), box(705, 230, 0.5)),
            "C": frame(box(315, 285, 0.91)),
            "D": frame(box(176, 304, 0.46), box(627, 208, 0.56)),
            "E": frame(),
            "F": frame(box(295, 271, 0.73), box(700, 320, 0.75)),
        },
    }
    pins = [
        {"label": "fish", "x": 0.34, "y": 0.58, "width": 0.14, "height": 0.13},
        {"label": "fish", "x": 0.67, "y": 0.38, "width": 0.14, "height": 0.13},
    ]
    queries = [
        {"name": "Pair at different heights", "target": "A", "pins": pins},
        {"name": "Single fish on the left", "target": "C", "pins": [dict(pins[0], x=0.33, y=0.53)]},
    ]
    return queries, runs, {}


def load_study(folder, dataset, videos=None):
    """Open an extracted experiment. Read video pixels only when a root is supplied."""
    folder = Path(folder).expanduser()
    manifest = folder / "manifests" / f"{dataset}.jsonl"
    queries = json.loads((folder / f"{dataset}-queries.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate sample IDs in the manifest")
    paths = sorted(path for path in (folder / "runs").glob(f"{dataset}-*") if path.is_dir())
    if not queries or not paths:
        raise ValueError("Expected queries and at least one saved run")
    for query in queries:
        validate(query)
        if query["target"] not in ids:
            raise ValueError(f"Unknown target {query['target']}")
    runs = {}
    for path, info in summaries(paths):
        if info["feature"] != "yoloe" or info["manifest_sha256"] != sha256(manifest):
            raise ValueError(f"Expected YOLOE results on {manifest.name} in {path.name}")
        frames = dict(predictions(path, info["samples"]))
        if len(frames) != info["samples"] or set(frames) != ids:
            raise ValueError(f"Sample IDs do not match in {path.name}")
        runs[path.name.removeprefix(f"{dataset}-")] = frames
    images = {}
    if videos:
        root = Path(videos).expanduser()
        for row in read_manifest(manifest, root):
            image = decode(root, row)
            image.thumbnail((800, 450))
            images[row["id"]] = image
    return queries, runs, images


def frame_name(key):
    file, sep, number = key.partition("#")
    return f"{Path(file).stem}  ·  {number}" if sep else f"Frame {file}"


def canvas(ax, key, frames, images, pins=(), *, detect=True, threshold=0.05, labels=True, rule="center"):
    """Draw normalized user placements and original pixel detections in one coordinate space."""
    row = frames[key]
    w, h = row["width"], row["height"]
    ax.set(xlim=(0, 1), ylim=(1, 0), xticks=[], yticks=[])
    ax.set_box_aspect(h / w)
    ax.set_facecolor("#16384a")
    for spine in ax.spines.values():
        spine.set_visible(False)
    if key in images:
        ax.imshow(images[key], extent=(0, 1, 1, 0), aspect="auto")
    else:
        for u in np.arange(0.1, 1, 0.1):
            ax.axvline(u, color="white", lw=0.6, alpha=0.13)
            ax.axhline(u, color="white", lw=0.6, alpha=0.13)
    if detect:
        for d in row["detections"]:
            if d["confidence"] < threshold:
                continue
            x, y, r, b = d["xyxy"]
            ax.add_patch(Rectangle((x / w, y / h), (r - x) / w, (b - y) / h, fill=False, ec=BOX, lw=1.7))
            if labels:
                # Keep the caption inside the panel even for edge detections.
                ax.text(
                    min(x / w, 0.71),
                    max(0.01, y / h - 0.077),
                    f"{d['label']} {d['confidence']:.2f}",
                    color=BOX,
                    weight="bold",
                    va="top",
                    size=8.5,
                    clip_on=True,
                    bbox={"facecolor": INK, "edgecolor": "none", "pad": 2, "alpha": 0.91},
                )
    for i, pin in enumerate(pins, 1):
        x, y = pin["x"], pin["y"]
        pw, ph = (0.25, 0.25) if rule == "iou" else (pin.get("width", 0.25), pin.get("height", 0.25))
        ax.add_patch(Rectangle((x - pw / 2, y - ph / 2), pw, ph, fill=False, ec=PIN, lw=2, ls="--"))
        ax.text(
            x,
            y,
            str(i),
            color=INK,
            ha="center",
            va="center",
            weight="bold",
            size=10,
            bbox={"boxstyle": "circle,pad=.28", "fc": PIN, "ec": INK, "lw": 1},
        )


def panels(query, runs, images, names):
    """Compare two detectors on the exact same input."""
    fig, axes = plt.subplots(1, len(names), figsize=(11, 3.9), squeeze=False, layout="constrained")
    for ax, name in zip(axes[0], names, strict=True):
        frames = runs[name]
        canvas(ax, query["target"], frames, images, threshold=0)
        ax.set_title(name, loc="left", color=INK, weight="bold", pad=10)
        labels = [d["label"] for d in frames[query["target"]]["detections"]]
        ax.set_xlabel(
            f"{len(labels)} boxes   /   {', '.join(sorted(set(labels))) or 'no detections'}",
            color=MUTED,
            loc="left",
            labelpad=8,
        )
    return fig


def gallery(query, frames, images, rule="center", confidence=0.05, count=3):
    """Display the best distinct frame matches for a query."""
    matches = ordered(query, frames, rule, confidence)
    rank = next((i for i, (key, _) in enumerate(matches, 1) if key == query["target"]), None)
    fig, axes = plt.subplots(1, count, figsize=(11, 3.35), squeeze=False, layout="constrained")
    fig.suptitle(
        f"Target rank  {rank or 'miss'}     /     Matches  {len(matches)}     /     {rule}",
        x=0.008,
        ha="left",
        weight="bold",
        color=INK,
        size=13,
    )
    for i, ax in enumerate(axes[0]):
        if i >= len(matches):
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No further match", color=MUTED, ha="center", transform=ax.transAxes)
            continue
        key, value = matches[i]
        canvas(ax, key, frames, images, query["pins"], threshold=confidence, labels=False, rule=rule)
        title = f"#{i + 1}    {value:.3f}" + ("    •    TARGET" if key == query["target"] else "")
        ax.set_title(title, loc="left", color=TEAL if key == query["target"] else INK, weight="bold", size=11)
        ax.set_xlabel(frame_name(key), color=MUTED, loc="left", size=9, labelpad=7)
    return fig


def hit_matrix(queries, runs, confidence=0.05):
    """Show counts so a small sample size stays visible."""
    counts = np.array(
        [
            [sum(0 < (evaluate(q, f, rule, confidence)["rank"] or 0) <= 5 for q in queries) for rule in RULES]
            for f in runs.values()
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 0.48 * len(runs) + 1.35), layout="constrained")
    ax.imshow(counts, vmin=0, vmax=len(queries), aspect="auto", cmap="GnBu")
    ax.set_xticks(range(3), ["Fixed box", "Center", "Resized box"])
    ax.set_yticks(range(len(runs)), list(runs))
    ax.tick_params(length=0, labelsize=10, pad=8, colors=INK)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (r, c), hits in np.ndenumerate(counts):
        ax.text(
            c,
            r,
            f"{hits} / {len(queries)}",
            ha="center",
            va="center",
            weight="bold",
            color="white" if hits / len(queries) > 0.6 else INK,
        )
    ax.set_title("Targets in the top five", loc="left", color=INK, pad=15, weight="bold", size=13)
    return fig


def explorer(queries, runs, images, initial=0, default=None):
    """Build an editable query without mutating any saved pins or predictions."""
    import ipywidgets as ui
    from ipyevents import Event

    selector = ui.Dropdown(
        options=[(q["name"], i) for i, q in enumerate(queries)], value=initial, description="Query"
    )
    variant = ui.Dropdown(options=list(runs), value=default or next(iter(runs)), description="Run")
    rule = ui.ToggleButtons(
        options=[("Fixed box", "iou"), ("Center", "center"), ("Resized", "resized")], value="center"
    )
    selected = ui.ToggleButtons()
    reset = ui.Button(description="Reset pins", icon="undo")
    overlay = ui.Checkbox(value=False, description="Show detections", indent=False)
    sliders = {
        k: ui.FloatSlider(
            description=k.title(),
            min=0 if k in ("x", "y") else 0.01,
            max=1,
            step=0.01,
            continuous_update=False,
            style={"description_width": "60px"},
        )
        for k in ("x", "y", "width", "height")
    }
    threshold = ui.FloatSlider(
        description="Min conf.",
        min=0,
        max=1,
        value=0.05,
        step=0.01,
        continuous_update=False,
        style={"description_width": "60px"},
    )
    target = ui.Image(format="png", layout=ui.Layout(width="100%", height="auto"))
    results = ui.Image(format="png", layout=ui.Layout(width="100%", height="auto"))
    message = ui.HTML()
    query = {}
    syncing = False

    def png(fig):
        data = BytesIO()
        fig.savefig(data, format="png", dpi=105, facecolor="white")
        plt.close(fig)
        return data.getvalue()

    def redraw(*_):
        if syncing:
            return
        frames = runs[variant.value]
        key = query["target"]
        frame = frames[key]
        fig = plt.figure(figsize=(6, 6 * frame["height"] / frame["width"]))
        canvas(
            fig.add_axes((0, 0, 1, 1)),
            key,
            frames,
            images,
            query["pins"],
            detect=overlay.value,
            threshold=threshold.value,
            labels=False,
            rule=rule.value,
        )
        target.value = png(fig)
        results.value = png(gallery(query, frames, images, rule.value, threshold.value))
        message.value = (
            f"<b>{escape(frame_name(key))}</b> &nbsp; · &nbsp; Click the target to move the selected pin."
        )

    def choose(*_):
        nonlocal syncing
        if syncing:
            return
        syncing = True
        pin = query["pins"][selected.value]
        for k, slider in sliders.items():
            slider.value = pin.get(k, 0.25)
        syncing = False
        redraw()

    def restore(*_):
        nonlocal syncing
        syncing = True
        query.clear()
        query.update(deepcopy(queries[selector.value]))
        selected.options = [(f"{i + 1} · {p['label']}", i) for i, p in enumerate(query["pins"])]
        selected.value = 0
        syncing = False
        choose()

    def move(event):
        pin = query["pins"][selected.value]
        for key, coordinate, dimension in [
            ("x", "relativeX", "boundingRectWidth"),
            ("y", "relativeY", "boundingRectHeight"),
        ]:
            pin[key] = round(max(0, min(1, event[coordinate] / event[dimension])), 3)
        choose()

    def edit(change):
        if syncing:
            return
        pin = query["pins"][selected.value]
        key = next(k for k, v in sliders.items() if change["owner"] is v)
        pin[key] = change["new"]
        if key in ("width", "height"):
            pin.setdefault("height", 0.25)
            pin.setdefault("width", 0.25)
            if rule.value != "resized":
                rule.value = "resized"
                return
        redraw()

    restore()
    selector.observe(restore, "value")
    selected.observe(choose, "value")
    for widget in (rule, variant, overlay, threshold):
        widget.observe(redraw, "value")
    for slider in sliders.values():
        slider.observe(edit, "value")
    reset.on_click(restore)
    clicks = Event(source=target, watched_events=["click"])
    clicks.on_dom_event(move)
    flow = ui.Layout(display="flex", flex_flow="row wrap", align_items="center")
    left = ui.VBox([target], layout=ui.Layout(flex="2 1 340px", min_width="0"))
    right = ui.VBox(
        [selected, *sliders.values(), threshold, overlay, reset], layout=ui.Layout(flex="1 1 335px")
    )
    return ui.VBox(
        [ui.Box([selector, variant], layout=flow), rule, message, ui.Box([left, right], layout=flow), results]
    )
