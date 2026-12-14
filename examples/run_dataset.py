"""Open this file in PyCharm and run it with the project interpreter."""

import os
from pathlib import Path

from cscience.features.benchmark.dataset import benchmark

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT / "runs" / "spot_benchmark"
VIDEOS = Path(os.environ.get("SPOT_VIDEOS", PROJECT / "data"))
DATASET = "mvk"  # Use "lhe" for the instrument collection.
MODE = "smoke"  # Up to two videos. Choose "full" for every distinct video.

RUN_NAME = "v1"  # Keep the name to resume or change it to start a new experiment.
FRAMES_PER_VIDEO = 8 if DATASET == "lhe" else 6
VIDEO_PATTERNS = ("*.mp4",)
VIDEOS_PER_GROUP = 50
BATCH_SIZE = 1
DEVICE = "auto"  # "cuda" requires a GPU, "cpu" forces CPU inference.
MODEL = "yoloe-26x-seg.pt"  # Relative to WORKSPACE, or an absolute path.

if __name__ == "__main__":
    benchmark(
        workspace=WORKSPACE,
        videos=VIDEOS,
        dataset=DATASET,
        mode=MODE,
        name=RUN_NAME,
        frames=FRAMES_PER_VIDEO,
        patterns=VIDEO_PATTERNS,
        group_size=VIDEOS_PER_GROUP,
        batch_size=BATCH_SIZE,
        device=DEVICE,
        model=MODEL,
    )
