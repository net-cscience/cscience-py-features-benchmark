# Paired SPOT screen

Use the Python 3.13 benchmark environment with the pinned YOLOE connector, FFmpeg and CUDA. Keep the entire workspace private. Run one stage at a time from the benchmark root. This workflow assumes complete full-v1 galleries, a single paired context selection per dataset and completed text, supplied, matched-crop 25, context 25 and context 50 runs.

## Freeze sources before any new screening

Set the workspace and a fresh output root. Source grouping uses case filenames for LHE and site plus period for MVK, collapsing numbered site variants. Inspect the proposed group files against known case and dive identities before review. Reserve every known reference source. If a case or session boundary changes, start a fresh split.

```powershell
$py = '.\.venv\Scripts\python.exe'
$b = 'runs\spot_benchmark'
$w = "$b\optimization\local-v2"
& $py -P examples/run_spot_optimization.py --workspace $b --preflight
& $py -P examples/run_spot_optimization.py --workspace $b --mode smoke --device cuda --output "$w\smoke" --resume
& $py -P examples/spot_source_groups.py --workspace $b --output "$w\groups"
& $py -P examples/run_spot_optimization.py --workspace $b --mode replay --groups "$w\groups" --output "$w\study" --review --resume
& $py -P examples/run_spot_optimization.py --workspace $b --mode replay --groups "$w\groups" --output "$w\study" --resume
```

Examine historical and crosscheck tables. The fold selector uses individual development videos to reproduce the historical result. Group uncertainty uses the supplied map. A single group has no interval.

## Run the CUDA screen and full comparison

```powershell
& $py -P examples/run_spot_optimization.py --workspace $b --mode full --device cuda --shared-decode 12 --groups "$w\groups" --output "$w\gpu" --resume
& $py -P examples/compare_spot_prompts.py --workspace $b --gpu "$w\gpu" --output "$w\quality" --board-check
foreach ($d in 'lhe','mvk') {
    & $py -P examples/spot_finalists.py --workspace $b --gpu "$w\gpu" --quality "$w\quality" --dataset $d --export "$w\profiles"
}
```

The shared screen keeps the original batch size of one, runs up to 12 FFmpeg readers and shares decoded frames across resident models. Choose the reader count according to available CPU and RAM. CUDA peaks include all resident models. Decode times sum concurrent tasks. Use `--screen-only` to inspect the development subset before expansion. Rerun without that flag to score only remaining frames for the best new prompt and the separate LHE low-floor diagnostic. Completed group receipts and input hashes protect resume. Use a new run for changed code, model, source, prompts or configuration.

The comparison script uses the same full gallery for every rule. The wide rule uses a position sigma of 0.10, a radius of 0.30, size IoU and confidence to the power 0.25. The optional board check applies a minimum width and height then clamps each box inside the board. It is a sensitivity analysis. It does not model the sequence of drag gestures.

Export supports a single verified context or matched-crop vector per canonical label. The UI reads the catalogue. The detector must use the prepared NPZ via `use-embedding`. Rebuilding from the UI text file loses the visual component. Use the generated profile only with a compatible SPOT build that supports the optional Confidence and Lossless settings. Reindex in a separate research collection if changing extraction. Never mix old and new detections.

## Independent test

Keep the machine proposals in the proposals folder separate. Open each study's review/index.html offline, annotate visible objects, save partial progress, and finish checking every frame before scoring. Include difficult and repeated objects. Save each reviewed targets.json in its dataset folder. Check group identities and the split hash. Review and freeze the development rule before running this command once per collection.

```powershell
foreach ($d in 'lhe','mvk') {
    & $py -P examples/spot_finalists.py --workspace $b --gpu "$w\gpu" --quality "$w\quality" --dataset $d --reviewed-targets "$w\study\$d\targets.json"
}
```

The independent baseline uses text prompts and overlap scoring to avoid unverifiable reference provenance. The candidate and arithmetic runtime rule share the selected detections. The first scoring run freezes queries, source split, prediction hashes and metrics. A repeat verifies the existing report. Do not tune on test results.

## Evaluate the first 20 results with plain-language pins

Use `spot_hit20.py` for an isolated comparison of saved detections and queries. It reports noisy Hit@20 first, followed by Hit@1, Hit@5, MRR and misses. The earlier screen and historical fold selection retain their original metrics. Approximate board scoring uses the stored extraction floor, a 3.5% minimum size, and distinct assignments. An optional file named `groups-<set>.json` maps visible names to detector labels. Place it next to the matching SPOT template manifest. For example, `{"Tool":["tube","shaft"],"Tube":["tube"]}` supports a general search and a more specific one on the same index. Use the visible names in the query pins. Without a group file, the command matches the stored labels directly.

```powershell
& $py -P examples/spot_hit20.py --predictions "$run\predictions.jsonl" --queries "$run\queries.json" --groups "$run\groups-example.json" --output "$run\top20"
```

Set `$run` to the input directory. Each prediction line must have a unique frame ID and a YOLOE result. Supply a JSON array of queries with name, target and pins, using normalized centre coordinates and optional width and height. Missing size defaults to 0.25 on each axis. Use a fresh output directory. Compare on identical galleries and pin placements. Keep labels, ground truth and model predictions separate.
