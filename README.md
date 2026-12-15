# CScience Python feature benchmarks

Run the public [CScience feature connectors](https://github.com/net-cscience/cscience-py-features-core) directly in Python. Select media once, run each configuration in a fresh process, then compare timings or replay spatial queries from the saved predictions. The benchmark runs independently of SPOT, .NET and the database.

## Run a YOLOE collection from PyCharm or the CLI

[examples/run_dataset.py](examples/run_dataset.py) and `cscience-bench dataset` accept the same arguments. Both compare two prompt caches on identical video frames. Videos, templates, reference queries and results stay local.

1. Follow [Install](#install) for prerequisites. Run `uv sync --locked --extra yoloe --extra notebook` at the repository root. In PyCharm select `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Linux.
2. Put the caches under `runs/spot_benchmark/templates/`. The default collection uses `mvk.npz` and `mvk-text.npz`. If you have a private bundle containing `spot_benchmark/`, extract it into `runs/` once. Existing installations can keep their input folders.
3. In PyCharm, edit the defaults at the top of [examples/run_dataset.py](examples/run_dataset.py), leave **Parameters** empty and press **Run**. Start with `MODE = "smoke"` for up to two videos. For example, set your local defaults as follows.

```python
VIDEOS = Path(r"D:\Datasets\mvk\videos")
DATASET = "mvk"
MODE = "smoke"
DEVICE = "auto"
```

Change `MODE` to `"full"` for the whole collection. Leave `FRAMES_PER_VIDEO = None` to use the selected dataset's default, or set a fixed count. Arguments in **Parameters** override the corresponding Python values for one run. For example, use `--mode full --batch-size 4`. Editing the script leaves the installed `cscience-bench dataset` defaults unchanged.

From a terminal at the repository root, use the following commands to inspect the defaults, run a smoke test, then sample every matching video.

```powershell
uv run --no-sync cscience-bench dataset --help
uv run --no-sync cscience-bench dataset --videos "D:\Datasets\mvk\videos"
uv run --no-sync cscience-bench dataset --videos "D:\Datasets\mvk\videos" --mode full
```

- `--videos` overrides `SPOT_VIDEOS`, which defaults to `data/`. The default `--workspace` is `runs/spot_benchmark/`. These two default directories are relative to the checkout for the script and the current directory for the installed command.
- `--dataset mvk` samples six frames per video. `--dataset lhe` selects the LHE caches and defaults to eight. Override with `--frames-per-video`. The recursive scan matches MP4 files by default. Use `--video-patterns "*.mp4" "*.mkv"` to include both formats.
- `--device auto` selects CUDA when available and otherwise uses CPU. The batch size defaults to one. The default model `yoloe-26x-seg.pt` can download on first use. A relative `--model` path resolves inside the workspace.

Each experiment writes to `<workspace>/results/<dataset>-<mode>-<run name>/`. The initial scan freezes a manifest. Restart the same configuration to reuse completed groups of 50 videos. An interrupted group restarts. Change `--run-name` from `v1` to a new name to rescan after changing the collection or settings. Run only one writer per experiment.

The launcher combines the groups before ranking. `report.csv` contains timings and detection statistics. Optional `references/<dataset>.json` files in the local workspace follow the [canvas query](#canvas-queries) format with extra `sha256` and `time_s` fields. References map to samples by file checksum and exact requested timestamp. To add new queries, edit the experiment's `<dataset>-queries.json` with IDs from its manifest, then rerun the script. This reuses the predictions and writes `metrics.csv` and `ranks.csv` when at least one query is present.

For visual review, copy [02_yoloe_dataset.ipynb](notebooks/02_yoloe_dataset.ipynb) into `runs/spot_benchmark/` and run all cells. This keeps rendered frames in an ignored directory. The notebook opens the most recent report by default and decodes frames on demand.

## Visual walkthrough

Open [Search by placing objects](notebooks/01_yoloe_canvas.ipynb) for a rendered example. To move and stretch the pins, run this command from the repository root with Python 3.13 and select **Run All** in JupyterLab.

```sh
uv run --locked --extra notebook jupyter lab notebooks/01_yoloe_canvas.ipynb
```

The included example uses six schematic frames and needs no model or GPU. In step 4, move the second pin, compare center and overlap scoring, then raise the confidence threshold. The editor updates the top three matches without rerunning inference.

To replay your own YOLOE runs, set `RESULTS` and `DATASET` in the input cell. The final section shows the expected layout. Set `VIDEOS` to the original media root for frame previews, or leave it unset for box diagrams. Keep copies containing private outputs outside the repository.

## Install

Use Python 3.13 and Git. Put FFmpeg and ffprobe on PATH for video or audio. OCR also needs the Tesseract executable. Model weights may download on first use.

The uv lock follows the core packages' CUDA 13.0 indexes on Linux and Windows. Choose one installation below. Replace `yoloe` with another feature name or `all` to install all six connectors.

**Locked environment**

```sh
uv sync --locked --extra yoloe
uv run --no-sync cscience-bench list
```

**CPU environment**

```sh
uv venv --python 3.13 .venv-cpu
# Activate .venv-cpu first. On Windows PowerShell use .venv-cpu\Scripts\Activate.ps1
source .venv-cpu/bin/activate
uv pip install --no-sources --torch-backend cpu -e ".[yoloe]"
cscience-bench list
```

The CPU install resolves dependencies separately from the CUDA lock. An existing environment with compatible PyTorch and torchvision can also use `python -m pip install -e ".[yoloe]"`. The Git dependencies pin the feature packages to a specific commit. For an environment that already contains the connectors, install the benchmark alone with `python -m pip install -e .`. The `rank` extra installs just the extra scoring dependency.

The following examples use an activated environment. With a synced uv project, prefix each call with `uv run --no-sync` to keep the selected extras.

| Feature and extra | Sample kinds | Saved output |
| --- | --- | --- |
| `yoloe` | video, image | Image dimensions and pixel boxes with labels and confidence |
| `clip` | video, image, text | Embedding |
| `clip-spatial` | video, image, text | Base vector and regional vectors with geometry, or one text vector |
| `ocr-tesseract` | video, image | Recognized text |
| `nsfw-image` | video, image | Classification result |
| `asr-whisper` | audio | Transcription result for each window |

## First run

Put clips in `data/` or point `--root` to your own folder. Keep manifests, weights, templates and results local. Raw vectors, OCR, transcripts, paths and predictions can contain sensitive data.

```sh
cscience-bench sample data --glob "*.mp4" --per-video 6 --out runs/frames.jsonl
cscience-bench run yoloe runs/frames.jsonl --root data --config examples/yoloe.json --out runs/baseline
```

[examples/yoloe.json](examples/yoloe.json) expects `templates/reef.npz` relative to the working directory. To start from scratch, copy [templates-reef.json](examples/templates-reef.json) into `templates/`, then set `embedding_mode` to `use-embedding-if-exists` in a local copy of the config for the first run. To rebuild after a prompt change, choose a new template name and matching manifest or explicitly use `create-new-embedding`, which replaces that cache. Return to `use-embedding` for measurements. This is the benchmark default. Classifier initialization includes any cache creation.

A config is a JSON object of arguments to the connector's `Config.load_defaults(overrides=...)`. Omit `namespace`, `mode` and `config_path`. Use `preferred_device` and `force_device` where supported. The runner's batch size controls calls into the connector. The connector may further subdivide them.

### Sampling and other inputs

- The sampler scans recursively, orders files by filename length and path, removes byte-identical copies by SHA-256, and stores root-relative filenames. Repeat `--exclude` for additional glob patterns.
- Video samples are requested at the midpoints of equal-duration intervals in the video stream. The manifest records requested seconds. Decoding uses FFmpeg seeking and RGB frames. Retain the manifest when reusing query IDs. Resampling with another count changes their meaning.
- A seek can return no image while the final frame is still visible. In that case the decoder retries once with a copy of the final frame and logs the recovered sample ID. Several timestamps in a short clip can show the same image. The manifest stays unchanged. A failed FFmpeg command or an empty retry still stops the run.
- Audio uses the first audio stream, mono 16 kHz WAV windows centered in each interval, capped at `--seconds`. Files without audio are skipped. Whisper processes each window individually.
- Each still image or nonempty line of a UTF-8 text file becomes a sample. The runner validates source checksums before loading the model. Consecutive images of different resolutions start separate batches.

```sh
cscience-bench sample data --kind image --glob "*.png" --out runs/images.jsonl
cscience-bench sample data --kind text --out runs/prompts.jsonl
cscience-bench sample data --kind audio --glob "*.mp4" --per-video 3 --seconds 10 --out runs/audio.jsonl
cscience-bench run clip runs/prompts.jsonl --root data --out runs/clip-text
cscience-bench run asr-whisper runs/audio.jsonl --root data --out runs/speech
```

## Compare runs

Use one fresh directory per run. A successful run writes `summary.json` last. Add `--print-results` to echo full prediction records.

```sh
cscience-bench run yoloe runs/frames.jsonl --root data --config templates/candidate.json --out runs/candidate
cscience-bench report runs/baseline runs/candidate --out runs/comparison.csv
cscience-bench rank runs/baseline runs/candidate --queries examples/queries.json --out runs/ranking
```

Create the candidate config locally. Both comparisons check for identical manifest hashes. For speed measurements, use the same device and batch size, keep other workloads idle and set e.g. `--batch-size 8 --warmup 2 --repeat 3` on **both** runs.

| File | Contents |
| --- | --- |
| `predictions.jsonl` | Full first-pass results in manifest order, including empty detections |
| `batches.csv` | Batch size, first sample ID, decode time and connector time per measured pass |
| `summary.json` | Effective config, model, device, versions, manifest checksum, available YOLOE file checksums, timings and detection counts |
| Report CSV | Per-run timings and counts of frames with a box covering at least 60% or 95% of the image for YOLOE |

Throughput divides measured inputs by connector-call time. CUDA calls synchronize at the measurement boundaries. Initialization, first-batch warm-up calls, decoding and output serialization are excluded. The p50 and p95 use nearest-rank batch durations, including partial batches. A large box is a diagnostic signal. A close-up or an extended scene can legitimately fill the frame.

### Canvas queries

Edit [queries.json](examples/queries.json) with exact target IDs from the manifest. Place one or more pins using the label, normalized center coordinates from the top left and optional normalized width and height. The three scoring rules use the same detections.

| Rule | Similarity multiplied by confidence |
| --- | --- |
| `iou` | IoU with a 0.25 × 0.25 box around the pin |
| `center` | Gaussian center distance with σ = 0.10 and cutoff 0.30 in normalized coordinates |
| `resized` | IoU with the supplied dimensions, falling back to 0.25 × 0.25 |

Boxes around pins are clipped to the frame. Every pin must match a distinct detection of the same label with a positive score. Maximum-weight assignment selects the best mean score. Ties break by sample ID. The output includes `ranks.csv` and `metrics.csv` with Hit@1, Hit@5, mean reciprocal rank and misses. A missing positive match at the target has a blank rank and contributes zero. These metrics measure retrieval of the selected frame. Detector precision and recall require separate annotations.

Replay a higher confidence threshold or the connector's linear area penalty without inference. This example leaves box scores unchanged through 45% area and reduces them to zero at 60%. The original detection threshold still applies. The runner rejects double application of the area penalty.

```sh
cscience-bench rank runs/baseline --queries examples/queries.json --area-penalty 0.45 0.60 --out runs/filtered
```

## Development

```sh
uv sync --locked
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

Tests use synthetic data and require no model downloads. The media test skips when FFmpeg is unavailable. To add a connector, pin its package in the optional dependencies, register its input methods in `connectors.py` and test the mapping back to input positions. Keep task-specific metrics separate from inference.
