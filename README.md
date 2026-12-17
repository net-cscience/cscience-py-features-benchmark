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

## YOLOE parameter study

Open [examples/run_parameter_study.py](examples/run_parameter_study.py) in PyCharm with the same interpreter and press **Run**. Edit the constants at the top or pass CLI overrides. The default study replays the saved `lhe-full-v1` and `mvk-full-v1` runs for both `supplied` and `text`. It needs only the `rank` extra and the experiment folders under `runs/spot_benchmark/results/`. Each folder needs its manifest, nonempty reference queries and the merged predictions and summary for each variant. The study reads these files without opening videos or loading YOLOE.

```powershell
uv run --no-sync python examples/run_parameter_study.py
uv run --no-sync python examples/run_parameter_study.py --datasets mvk --variants text --sigmas 0.065 --powers 0.5 --thresholds 0.05 --penalties none --errors 0.05:0.20
```

The second command isolates the notebook's position and size settings alongside the three baseline rules. Use `--datasets v3c` for an existing V3C experiment with labelled queries. To prepare another collection, first [run the dataset launcher](#run-a-yoloe-collection-from-pycharm-or-the-cli) with the matching dataset name, videos and caches. A missing or incompatible run is reported after the other runs finish, with a nonzero exit status.

| Parameter | Default values |
| --- | --- |
| Geometry | Fixed 0.25 × 0.25 IoU, centre distance, resized IoU, position × size |
| Position × size σ | 0.03, 0.05, 0.065, 0.08, 0.10, 0.15 |
| Confidence exponent | 0, 0.25, 0.5, 0.75, 1 |
| Minimum confidence | 0.05, 0.10, 0.15, 0.25 |
| Linear area penalty | Off, 45–60%, 60–95%, 80–98% of frame area |
| Multiple pins | Arithmetic or geometric mean, distinct detections for all pins |
| Placement error (centre, size) | Exact, (2.5%, 0), (5%, 0), (0, 20%), (5%, 20%), (10%, 20%) |

Position × size multiplies the IoU of the centre-aligned boxes by a Gaussian of their original centre distance. Both distance rules exclude distances above 0.30 in normalized coordinates. The centre baseline fixes σ at 0.10. Apply the area penalty before thresholding and multiplying similarity by the remaining confidence raised to the selected power. A zero power ignores confidence only after filtering. The extraction threshold is a lower bound. Start from unpenalized predictions.

The grid has 720 settings for all-single-pin queries and 1,440 when multi-pin queries are present. Each query gets one exact placement and 100 trials for each of the five error pairs. The seed pairs the draws across settings, error levels and variants. Centre offsets are uniform fractions of frame width and height. Size offsets are uniform fractions of pin width and height. Values are clipped to normalized bounds. A miss contributes zero to Hit@1, Hit@5 and MRR. Equal scores use ascending sample ID.

### Reading the study

Open `studies/comparison-<id>.csv` in the workspace. Each row links a dataset and variant to its best setting and held-out scores. Study directories under `studies/<experiment>/<variant>/<id>/` contain the following files.

| File | Contents |
| --- | --- |
| `coverage.csv` | Required and available label counts on the target. Missing labels or too few boxes prevent a complete match under every setting. |
| `leaderboard.csv` | Settings sorted by mean noisy Hit@5, then noisy MRR, then exact MRR. Every query and noisy condition has equal weight. |
| `metrics.csv`, `per_query.csv` | Scores by error condition and query. Join on the setting number within this run. A blank original rank means a miss. |
| `held_out.csv` | For each source video, select the setting on all other target videos and score its queries against the full gallery. Requires at least two target videos. The comparison weights folds by query count. |
| `plan.json`, `checkpoints/` | Input checksums, settings, seed and rank matrices per query. Rows index settings. Columns contain the exact rank followed by each error block in plan order. Zero denotes a miss. |

Run the same command to resume. Changing the input data, grid, trial count or seed starts a separate study. Use `--workers 1` for lower memory use. Run one writer per study. Treat the leaderboard as tuning data. Repeated placements measure sensitivity on the same targets and cannot replace additional labelled videos.

### Optional visual prompt weighting

The supplied cache may mix crops and different wording. To isolate image weight, reuse the frozen text cache and provide an **image-only** `templates/<dataset>-visual.npz` with matching classes and model. Alternatively, put only the `images` and `image_root` entries from your crop manifest into `templates/templates-<dataset>-visual.json`. The connector creates the missing visual cache on first use. Keep the crop paths relative to that manifest. Use a fresh cache after changing crops.

```powershell
uv run --no-sync python examples/run_parameter_study.py --datasets lhe --variants text --visual-percent 25 50 75 100
```

This explicitly requests four new YOLOE passes. It requires the `yoloe` extra, FFmpeg, the original videos, text cache, device and model from the standard 640 px dataset run. The text baseline represents 0%. The script aligns classes by name, normalizes both vectors and normalizes their weighted sum. A share of 100% uses visual prompts alone. Each blend reuses the original manifest and stores its own resumable inference groups under `mixes/`. The scoring grid runs on each completed blend.

Leave `MODEL = None` to use the saved model path. If the standard `yoloe-26x-seg.pt` is missing, the study checks the Ultralytics weights directory and downloads the pinned model into the workspace if needed. To use an existing copy elsewhere, set `MODEL = Path(r"D:\models\yoloe-26x-seg.pt")` in PyCharm or pass `--model "D:\models\yoloe-26x-seg.pt"`. Relative paths resolve inside the workspace. The SHA-256 must match the original plan. Rerun the same study to resume. Replaying completed blends with their caches requires no weights.

### Compare contextual prompts with matched crops on LHE and MVK

The `context` variant sends YOLOE a complete reference frame with the object's pixel box. The `matched-crop` variant sends only the pixels inside the same box. Both use the same objects, labels, text archive, gallery and placement trials. The original `visual` set remains available as a separate baseline.

**Restoring saved runs.** The workspace is the folder containing both `results/` and `templates/`. These folders are local and excluded from Git. If a plan is missing, extract the saved workspace and check for `results/lhe-full-v1/plan.json` and `results/mvk-full-v1/plan.json`. Keep the corresponding manifests, queries, merged predictions, summaries and text caches together. You can verify them without decoding videos.

```powershell
uv run --no-sync python examples/prepare_context_prompts.py --workspace "runs/spot_benchmark - Copy" --plan-only
```

Use the same `--workspace` for preparation and the study, or edit `WORKSPACE` in both scripts. With the original defaults, if none of the requested experiment folders exist, both scripts look for one matching extracted workspace under `runs/`, including nested `spot_benchmark*` folders. If several copies match, choose one explicitly. The scripts keep partial default runs in place and never combine different workspaces.

1. Sync the updated connector with `uv sync --locked --extra yoloe --extra notebook`. Keep your existing `results/lhe-full-v1`, `results/mvk-full-v1`, text caches and source videos in place.
2. Run [examples/prepare_context_prompts.py](examples/prepare_context_prompts.py) in PyCharm. This reads the saved text and supplied detections, checks the selected videos and decodes only the reference frames with FFmpeg. Use `--plan-only` to generate the selections without videos. Preparation needs no GPU.
3. Open each printed `review.html` locally. Check the proposed labels, especially open jaws and printed shafts. Drag on a frame to redraw a box or uncheck **Keep** to exclude a poor example. Keep at least one example per label. To apply edits, download the selection, replace `prompts/<experiment>/selection.json` in the workspace and rerun preparation. Leave the generated subfolders unchanged.
4. Run [examples/run_parameter_study.py](examples/run_parameter_study.py) with the following PyCharm defaults or CLI arguments.

```python
DATASETS = ("lhe", "mvk")
VARIANTS = ("text",)
PROMPT_SOURCES = ("matched-crop", "context")
VISUAL_PERCENT = (25, 100)
```

```powershell
uv run --no-sync python examples/prepare_context_prompts.py
uv run --no-sync python examples/run_parameter_study.py --variants text --prompt-sources matched-crop context --visual-percent 25 100
```

This schedules four fresh passes per dataset. Start with `--visual-percent 25` for two passes per dataset. Compare equal percentages in `studies/comparison-*.csv` using held-out Hit@5, MRR and `eligible_targets`. The `near_full_frame_rate` column gives the fraction of all sampled frames with any raw detection covering at least 90% of the frame, before scoring penalties. Check `coverage.csv` for missing labels. The original gallery still includes the reference videos as distractors.

**Selection rules.** The first preparation takes up to three highest-scoring proposals per class from distinct videos, excluding every query video's SHA-256, including aliases. It rounds boxes outwards, requires at least 12 pixels per side and at most 40% frame area. Detector scores are selection heuristics. Review each class before interpreting results. Use `--proposals text` or `--examples-per-class 5` to change the initial selection. Existing selections are preserved. Rename the editable file before requesting new proposals.

**Reproducibility.** Both manifests, PNGs, source references, review page and selection snapshot live in `prompts/<experiment>/<selection hash>/`. A changed selection gets its own folder, caches and inference groups. Prepared caches use `use-embedding-if-exists`. Completed runs can be replayed without weights or videos. Keep the prompt folders private alongside the dataset workspace.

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
| Report CSV | Per-run timings and counts of frames with a box covering at least 60%, 90% or 95% of the image for YOLOE |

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

## SPOT multi-GPU reports

Use the `main-multi-gpu` branch with matching SPOT and connector versions. The ordinary benchmark remains independent of SPOT. The optional report reads a parent summary beside its workers' JSONL files. It has no GPU or database dependency.

```bash
python3 src/cscience/features/benchmark/gpu_report.py /path/to/timings/gpu-EXAMPLE.json
PYTHONPATH=src python3 -m unittest discover -s tests -p test_gpu_report.py
```

Use `--compare` with three or more summary paths per configuration. Compare one extractor with two on the reference card or add a second card. You can also increase the fixed extractor count on the same ordered set of GPUs. Keep writer totals fixed and match sampling, inputs, profiles and batch sizes. Restore the same database and thumbnail snapshot between trials. The ratio uses median total wall seconds including startup. Report initialization separately by subtracting extraction time and allowing for final reconciliation.

Each journal must match a process ID and GPU UUID in the group summary. `placement` lists the GPU for each process in slot order. Adaptive runs include the extractor bounds, preferred count and decisions. Use individual reports for these runs. `--compare` requires fixed extractor and writer counts within each configuration.

`work_s` sums provider host-call durations. `active_s` measures their union. `simultaneous_s` counts wall seconds with multiple workers in provider calls. These describe host intervals. CUDA event duration in Debug includes the elapsed stream interval around the bridge call and can include idle time. Never add child GPU batches to their enclosing feature time. Validate model outputs separately. Coverage hashes detect differing source IDs, frame counts, features and row counts only.
