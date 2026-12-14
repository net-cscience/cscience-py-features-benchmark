"""Compare two YOLOE template sets on a video collection."""

import argparse
import os
from pathlib import Path

from cscience.features.benchmark.cli import add_dataset_arguments, run_dataset

# Edit these defaults and press Run in PyCharm. CLI flags override individual values.
PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT / "runs" / "spot_benchmark"
VIDEOS = Path(os.environ.get("SPOT_VIDEOS") or PROJECT / "data")  # Or Path(r"D:\Datasets\mvk\videos")
DATASET = "mvk"  # "mvk" or "lhe"
MODE = "smoke"  # "smoke" for two videos, "full" for the whole collection
RUN_NAME = "v1"  # Keep the name to resume, change it to start over.

FRAMES_PER_VIDEO = None  # Use 6 for MVK and 8 for LHE, or set a fixed integer.
VIDEO_PATTERNS = ("*.mp4",)
VIDEOS_PER_GROUP = 50
BATCH_SIZE = 1
DEVICE = "auto"  # "auto", "cuda" or "cpu"
MODEL = "yoloe-26x-seg.pt"  # Relative to WORKSPACE, or an absolute path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_arguments(parser, PROJECT, frames_per_video=FRAMES_PER_VIDEO, video_patterns=VIDEO_PATTERNS)
    parser.set_defaults(
        workspace=WORKSPACE,
        videos=VIDEOS,
        dataset=DATASET,
        mode=MODE,
        name=RUN_NAME,
        group_size=VIDEOS_PER_GROUP,
        batch_size=BATCH_SIZE,
        device=DEVICE,
        model=MODEL,
    )
    run_dataset(parser, **vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
