"""Compare two YOLOE caches on the same video samples, with resumable groups."""

import csv
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from itertools import batched, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import connectors, runner
from .report import compare
from .samples import sha256, source_samples

DEFAULT_MODEL = "yoloe-26x-seg.pt"
DEFAULT_SHA256 = "d08d390a08f98195f7c87807839fe4ff93a5491645fef1bc3bf0700efafdd639"


def default_weights(destination):
    """Look in the Ultralytics cache before downloading the pinned asset."""
    try:
        from ultralytics.utils import SETTINGS
        from ultralytics.utils.downloads import attempt_download_asset
    except ModuleNotFoundError as exc:
        raise ValueError("Install the yoloe extra to download the model and run inference") from exc

    cached = Path(SETTINGS["weights_dir"]) / DEFAULT_MODEL
    if cached.is_file():
        return cached
    print(f"Downloading {DEFAULT_MODEL} to {destination.resolve()}", flush=True)
    try:
        return Path(attempt_download_asset(str(destination)))
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"Could not download {DEFAULT_MODEL}. Supply a local copy with --model. {exc}"
        ) from exc


def resolve_weights(plan, *, workspace=Path("."), model=None):
    """Only fetch the standard model. Verify all sources against the frozen dataset plan."""
    source = Path(plan["model"] if model is None else model).expanduser()
    weights = workspace / source
    expected = plan["model_sha256"]
    if (
        not weights.is_file()
        and model is None
        and source == Path(DEFAULT_MODEL)
        and expected == DEFAULT_SHA256
    ):
        weights = default_weights(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Missing model {weights.resolve()}. Supply the original file with --model.")
    if sha256(weights) != expected:
        raise ValueError(f"Model checksum mismatch for {weights.resolve()}. Expected SHA-256 {expected}.")
    return weights


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def saved_plan(experiment):
    path = experiment / "plan.json"
    if not path.is_file():
        available = sorted(p.parent.name for p in experiment.parent.glob("*/plan.json"))
        hint = f" Available runs: {', '.join(available)}." if available else ""
        raise FileNotFoundError(
            f"Missing saved run plan {path}.{hint} Set --workspace to the folder containing results/ "
            "and templates/, or extract your saved benchmark there. Check --mode and --run-name."
        )
    return read(path)


def save(path, data):
    """Publish only complete files."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    tmp.replace(path)


def select(videos, frames, mode, patterns, references):
    """Prefer known targets for a quick smoke test. Use CLI ordering for the full scan."""
    paths = {p for pat in patterns for p in videos.rglob(pat, case_sensitive=False) if p.is_file()}
    preferred = {Path(q["target"].rsplit("#", 1)[0]).name for q in references} if mode == "smoke" else set()
    ordered = sorted(paths, key=lambda p: (p.name not in preferred, len(p.name), p.as_posix()))
    print(f"Found {len(paths)} files. Sampling {frames} frames per distinct video.", flush=True)

    def progress():
        for i, path in enumerate(ordered, 1):
            if i == 1 or i % 25 == 0:
                print(f"Scanning file {i}/{len(paths)}   {path.name}", flush=True)
            yield path

    samples = source_samples(videos, progress(), "video", frames, 10)
    rows = list(islice(samples, frames * 2) if mode == "smoke" else samples)
    if not rows:
        raise ValueError(f"No videos matching {patterns} in {videos}")
    return rows


def match_queries(references, rows):
    """A filename or ordinal alone does not identify the same reference frame."""
    targets = {(r["sha256"], r["time_s"]): r["id"] for r in rows}
    queries = []
    for ref in references:
        key = (ref["sha256"], ref["time_s"])
        if key in targets:
            queries.append({"name": ref["name"], "target": targets[key], "pins": ref["pins"]})
    print(f"Reference queries matched by video checksum and timestamp: {len(queries)}/{len(references)}")
    return queries


def merge(parts, dest, manifest, rows):
    """Join non-overlapping predictions before computing global retrieval ranks."""
    summaries = [read(p / "summary.json") for p in parts]
    first = summaries[0]
    for info in summaries:
        for field in ("connector", "file_sha256", "versions", "gpu", "ffmpeg", "batch_size"):
            if info.get(field) != first.get(field):
                raise ValueError(f"Inconsistent {field} in {dest.name}. Use a fresh --run-name.")
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        times = []
        with (
            (folder / "batches.csv").open("w", newline="", encoding="utf-8") as metrics,
            (folder / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as predictions,
        ):
            expected = iter(rows)
            writer = csv.writer(metrics)
            writer.writerow(["repeat", "batch", "first_id", "count", "decode_s", "inference_s"])
            for part, info in zip(parts, summaries, strict=True):
                with (part / "batches.csv").open(newline="", encoding="utf-8") as file:
                    measured = 0
                    for row in csv.DictReader(file):
                        measured += int(row["count"])
                        times.append(float(row["inference_s"]))
                        writer.writerow(
                            [
                                1,
                                len(times),
                                row["first_id"],
                                row["count"],
                                row["decode_s"],
                                row["inference_s"],
                            ]
                        )
                if measured != info["samples"]:
                    raise ValueError(f"Incomplete batch timings in {part}")
                with (part / "predictions.jsonl").open(encoding="utf-8") as file:
                    for line in file:
                        prediction = json.loads(line)
                        if prediction.pop("result", None) is None or prediction != next(expected, None):
                            raise ValueError(f"Predictions do not match the manifest in {part}")
                        predictions.write(line)
            if next(expected, None) is not None:
                raise ValueError("Incomplete predictions")
        counts = Counter()
        for info in summaries:
            counts.update(info["detections_by_label"])
        total = {
            field: sum(info[field] for info in summaries)
            for field in ["initialization_s", "warmup_s", "warmup", "decode_s", "sources", "empty_samples"]
        }
        summary = dict(first)
        summary.update(
            total,
            groups=len(parts),
            samples=len(rows),
            manifest_sha256=sha256(manifest),
            detections_by_label=dict(counts),
            **runner.timing_summary(times, len(rows)),
        )
        save(folder / "summary.json", summary)
        folder.rename(dest)


def measure(out, manifest, rows, videos, variant, config, group_size, batch_size, *, verify_groups=False):
    """Keep one loaded model per variant. An unfinished group is rerun in a fresh directory."""
    dest = out / "runs" / variant
    work = out / "groups" / variant
    work.mkdir(parents=True, exist_ok=True)
    cfg = work / "config.json"
    save(cfg, config)
    parts = []
    loaded = None

    def loader(*args):
        nonlocal loaded
        if loaded is None:
            loaded = connectors.load(*args)
        return loaded

    count = (len(rows) + group_size - 1) // group_size
    for index, group in enumerate(batched(rows, group_size), 1):
        part = work / f"{index:05}"
        batch_manifest = part.with_suffix(".jsonl")
        write_manifest(batch_manifest, group)
        print(f"{variant}   group {index}/{count}   {len(group)} frames", flush=True)
        if part.exists():
            if verify_groups:
                receipt = read(part / "checksums.json")
                if receipt != group_checksums(part):
                    raise ValueError(f"Changed inference checkpoint {part}")
            info = read(part / "summary.json")
            if info["manifest_sha256"] != sha256(batch_manifest) or info["samples"] != len(group):
                raise ValueError(f"Group {index} differs from stored data. Use a fresh --run-name.")
            print("Already complete")
        else:
            with TemporaryDirectory(dir=work) as tmp:
                group_run = Path(tmp) / "result"
                runner.run(
                    "yoloe",
                    batch_manifest,
                    videos,
                    group_run,
                    config=cfg,
                    batch_size=batch_size,
                    warmup=int(loaded is None),
                    loader=loader,
                )
                if verify_groups:
                    save(group_run / "checksums.json", group_checksums(group_run))
                group_run.rename(part)
        parts.append(part)
    merge(parts, dest, manifest, rows)
    return dest


def group_checksums(folder):
    return {name: sha256(folder / name) for name in ("summary.json", "batches.csv", "predictions.jsonl")}


def worker(workspace, out, variant):
    """Measure a single template set using the saved plan."""
    plan = read(out / "plan.json")
    device = plan["device"]
    if device != "cpu":
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this interpreter")
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    dataset = plan["dataset"]
    template = dataset if variant == "supplied" else dataset + "-text"
    manifest = out / "manifests" / f"{dataset}.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    # The worker runs in the workspace. Preserve relative paths in existing group metadata.
    weights = resolve_weights(plan)
    config = {
        "template_folder": str(workspace / "templates"),
        "template_name": template,
        "embedding_mode": "use-embedding",
        "model_name": str(weights),
        "preferred_device": device,
        "force_device": True,
        "image_size": 640,
        "confidence": 0.05,
        "batch_size": plan["batch_size"],
    }
    measure(
        out,
        manifest,
        rows,
        Path(plan["videos"]),
        f"{dataset}-{variant}",
        config,
        plan["group_size"] * plan["frames"],
        plan["batch_size"],
    )


def run_worker(workspace, out, variant):
    """Isolate each template set so the first model releases GPU memory before the next run."""
    subprocess.run(
        [sys.executable, "-u", "-P", "-m", __name__, str(out), variant],
        cwd=workspace,
        check=True,
    )


def compare_templates(workspace, out, plan, questions):
    dataset = plan["dataset"]
    manifest = out / "manifests" / f"{dataset}.jsonl"
    runs = []
    for variant in ("supplied", "text"):
        folder = out / "runs" / f"{dataset}-{variant}"
        if not folder.exists():
            run_worker(workspace, out, variant)
        else:
            print(f"Reusing completed run {folder.name}")
        info = read(folder / "summary.json")
        if info["manifest_sha256"] != sha256(manifest):
            raise ValueError(f"Manifest mismatch in {folder}")
        template = dataset if variant == "supplied" else dataset + "-text"
        if info["file_sha256"] != {"model": plan["model_sha256"], "templates": plan["templates"][template]}:
            raise ValueError(f"Unexpected weights or prompt embeddings in {folder}")
        runs.append(folder)
    devices = {read(path / "summary.json")["connector"]["device"] for path in runs}
    if len(devices) > 1:
        raise ValueError("Runs used different devices. Set --device explicitly and choose a new --run-name.")
    with TemporaryDirectory(dir=out) as tmp:
        report = Path(tmp) / "report.csv"
        compare(runs, report)
        if read(questions):
            from .ranking import rank

            result = Path(tmp) / "ranking"
            rank(runs, questions, result, confidence=0.05)
            for file in ("metrics.csv", "ranks.csv"):
                (result / file).replace(out / file)
        else:
            for file in ("metrics.csv", "ranks.csv"):
                if (out / file).exists():
                    (out / file).replace(out / f"previous-{file}")
            print("No matching reference queries. See README.md to add your own. No ranks calculated.")
        report.replace(out / "report.csv")


def benchmark(
    *,
    workspace: Path,
    videos: Path,
    dataset: str,
    mode: str,
    name: str,
    frames: int,
    patterns: tuple[str, ...],
    group_size: int,
    batch_size: int,
    device: str,
    model: str,
):
    """Freeze the input manifest and evaluate both runs across all completed groups."""
    start = perf_counter()
    workspace = workspace.expanduser().resolve()
    videos = videos.expanduser().resolve()
    if not videos.is_dir():
        raise ValueError(f"Video folder {videos} does not exist. Set --videos or SPOT_VIDEOS.")
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", dataset)
        or mode not in {"smoke", "full"}
        or device not in {"auto", "cpu", "cuda"}
    ):
        raise ValueError("Check --dataset, --mode and --device")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or min(batch_size, group_size, frames) < 1:
        raise ValueError("Use a simple run name and positive sizes")
    if not connectors.installed("cscience-feature-yoloe") or not connectors.installed("scipy"):
        raise RuntimeError(
            "Select the project interpreter after uv sync --locked --extra yoloe --extra notebook"
        )
    for tool in ("ffprobe", "ffmpeg"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} must be on PATH. Restart PyCharm after installation.")
    out = workspace / "results" / f"{dataset}-{mode}-{name}"
    print(f"Experiment: {out}", flush=True)
    templates = {}
    for template in (dataset, dataset + "-text"):
        cache = workspace / "templates" / f"{template}.npz"
        if not cache.is_file():
            raise FileNotFoundError(f"Missing template cache {cache}. See the PyCharm setup in README.md.")
        templates[template] = sha256(cache)
    model = str(model)
    weights = workspace / model
    if not weights.is_file() and model != DEFAULT_MODEL:
        raise FileNotFoundError(weights)
    expected = sha256(weights) if weights.is_file() else DEFAULT_SHA256
    plan = {
        "videos": str(videos),
        "dataset": dataset,
        "mode": mode,
        "frames": frames,
        "patterns": list(patterns),
        "model": model,
        "model_sha256": expected,
        "device": device,
        "batch_size": batch_size,
        "group_size": group_size,
        "templates": templates,
        "torch": connectors.installed("torch"),
    }
    manifest = out / "manifests" / f"{dataset}.jsonl"
    references = workspace / "references" / f"{dataset}.json"
    refs = read(references) if references.exists() else []
    if (out / "plan.json").exists():
        print("Reusing the frozen video list. Use a new --run-name to rescan the folder.")
        if read(out / "plan.json") != dict(plan, manifest_sha256=sha256(manifest)):
            raise ValueError("Settings, templates or manifest changed. Choose a fresh --run-name.")
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    else:
        if (out / "runs").exists() or (out / "groups").exists():
            raise ValueError("Missing plan for existing results. Use a fresh --run-name.")
        rows = select(videos, frames, mode, patterns, refs)
        write_manifest(manifest, rows)
        save(out / "plan.json", dict(plan, manifest_sha256=sha256(manifest)))
    print(f"{len(rows) // frames} videos, {len(rows)} frames per template set.")
    questions = out / f"{dataset}-queries.json"
    if not questions.exists():
        save(questions, match_queries(refs, rows))
    print(
        f"Evaluating {len(read(questions))} reference queries. Group size: {group_size} videos.", flush=True
    )
    compare_templates(workspace, out, plan, questions)
    print(f"Finished in {perf_counter() - start:.1f} s this invocation. Results: {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in {"supplied", "text"}:
        raise SystemExit("Run cscience-bench dataset or examples/run_dataset.py.")
    worker(Path.cwd(), Path(sys.argv[1]), sys.argv[2])
