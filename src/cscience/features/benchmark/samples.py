"""Select reproducible inputs and decode them independently of feature code."""

import hashlib
import io
import json
import math
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path

from PIL import Image


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def media_command(*args: str) -> bytes:
    process = subprocess.run(args, capture_output=True, check=False)
    if process.returncode:
        raise ValueError(process.stderr.decode(errors="replace").strip() or f"{args[0]} failed")
    return process.stdout


def positions(path: Path, kind: str, count: int, seconds: float):
    if kind == "image":
        yield {}
        return
    if kind == "text":
        with path.open("rb") as file:
            offset = 0
            for number, line in enumerate(file, 1):
                if line.decode("utf-8-sig").strip():
                    yield {"line": number, "offset": offset}
                offset += len(line)
        return

    probe = json.loads(
        media_command(
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,duration:format=duration",
            "-of",
            "json",
            str(path),
        )
    )
    stream = next((s for s in probe["streams"] if s["codec_type"] == kind), None)
    if stream is None:
        print(f"Skipping {path.name} (no {kind} stream)")
        return
    duration = float(stream.get("duration") or probe["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid duration for {path}")
    # Equal numbers of observations per source, including short shots.
    for i in range(count):
        time = (i + 0.5) * duration / count
        if kind == "video":
            yield {"time_s": round(time, 6)}
        else:
            length = min(seconds, duration / count)
            yield {"time_s": round(time - length / 2, 6), "duration_s": round(length, 6)}


def source_samples(root, paths, kind, count, seconds):
    """Yield samples in caller-supplied source order, keeping the first copy of each file."""
    seen = {}
    for path in paths:
        relative = path.relative_to(root).as_posix()
        digest = sha256(path)
        if digest in seen:
            print(f"Duplicate {relative} matches {seen[digest]}")
            continue
        seen[digest] = relative
        for i, pos in enumerate(positions(path, kind, count, seconds), 1):
            yield {"id": f"{relative}#{i:04}", "path": relative, "sha256": digest, "kind": kind, **pos}


def sample(root: Path, out: Path, kind: str, pattern: str, exclude: list[str], count: int, seconds: float):
    if count <= 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Sample count and clip length must be positive")
    root = root.resolve()
    paths = (
        path
        for path in root.rglob(pattern)
        if path.is_file()
        and not any(
            fnmatchcase(path.relative_to(root).as_posix(), x) or fnmatchcase(path.name, x) for x in exclude
        )
    )
    ordered = sorted(paths, key=lambda p: (len(p.name), p.as_posix()))
    rows = list(source_samples(root, ordered, kind, count, seconds))
    if not rows:
        raise ValueError("No matching inputs")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=file)
    print(f"{len(rows)} samples from {len({r['path'] for r in rows})} sources in {out}")


def read_manifest(manifest: Path, root: Path) -> list[dict]:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty manifest with unique sample IDs")
    if len({row["kind"] for row in rows}) != 1:
        raise ValueError("Each manifest must contain one input kind")
    if rows[0]["kind"] not in {"image", "video", "text", "audio"}:
        raise ValueError("Unsupported input kind")
    checked = {}
    for row in rows:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or Path(row["path"]).is_absolute():
            raise ValueError(f"Invalid media path {path}")
        if path not in checked:
            checked[path] = sha256(path)
        if checked[path] != row["sha256"]:
            raise ValueError(f"Input checksum mismatch for {path}")
    return rows


def decode(root: Path, row: dict):
    path = (root / row["path"]).resolve()
    kind = row["kind"]
    if kind == "text":
        with path.open("rb") as file:
            file.seek(row["offset"])
            return file.readline().decode("utf-8-sig").strip()
    if kind == "image":
        with Image.open(path) as image:
            return image.convert("RGB")
    ffmpeg = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    source = ["-ss", str(row["time_s"]), "-threads", "1", "-i", str(path)]
    if kind == "audio":
        return media_command(
            *ffmpeg,
            *source,
            "-map",
            "0:a:0",
            "-t",
            str(row["duration_s"]),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            "pipe:1",
        )
    output = ["-map", "0:v:0", "-frames:v", "1", "-threads", "1", "-c:v", "png", "-f", "image2pipe", "pipe:1"]
    data = media_command(*ffmpeg, *source, *output)
    if not data:
        sample_id = row.get("id", row["path"])
        # An accurate seek can discard the last frame while it is still on screen.
        # Keep the preceding frames, clone the last one once, then trim at the seek time (PTS 0).
        data = media_command(
            *ffmpeg, "-noaccurate_seek", *source, "-vf", "tpad=stop_mode=clone:stop=1,trim=start=0", *output
        )
        if not data:
            raise ValueError(f"No frame decoded for {sample_id} at {row['time_s']}s")
        print(f"Recovered {sample_id} at {row['time_s']}s with final-frame padding", file=sys.stderr)
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")
