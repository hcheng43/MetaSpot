# MetaSpot V2.1 — all 180 study WSIs

This is the team's existing HTML/CSS/JavaScript review interface, integrated with the project's trained V2 models and actual CAMELYON16 experiment outputs. The original design, dark/light modes, sidebar, slide library, review layout, region assessments, notes and JSON reports are retained. All production demo fixtures, decorative patch grids, fake case entries and sample-only imagery have been removed.

## Install and run (Windows GPU host)

Place this `app/` directory directly inside the existing MetaSpot repository (`D:\MetaSpot\app`). If an `app/` already exists, back it up separately before replacing it. Do not replace `src/`, `data/`, `results/`, or `configs/`.

Use the project's existing Python environment. No Node dependency or extra Python package is required beyond the project's existing pandas, pyarrow, NumPy, Pillow, OpenSlide and PyTorch stack.

```powershell
cd D:\MetaSpot
.\.venv\Scripts\Activate.ps1
python app/server.py --root . --check
```

The check verifies the frozen SHA-256 fingerprints, all 180 slide paths and tissue masks, the 120/20/34/6 disjoint split membership, and the primary C=50% (exhaustive 100%), B=5% cached review queues for the test split and validation split (when complete validation artifacts exist) against the single-slide selection and tissue-area ranking implementation. It also reads a native patch and WSI thumbnail. This is a CPU/data check, not a new model training or inference run. If a check fails, stop and inspect the error; do not change the frozen configuration to make it pass.

After the check succeeds:

```powershell
python app/server.py --root . --port 4173
```

Open **http://127.0.0.1:4173**. Keep the terminal running. Press Ctrl+C to stop. If the port is occupied, select another port, e.g. `--port 4174`. When using VS Code Remote-SSH, forward port 4173 using the Ports tab and open the forwarded local URL on the Mac. The server binds to loopback only. It has no authentication and must not be exposed to the public internet.

## Demonstration

1. The slide library lists all 180 actual V2 WSIs and their actual fine candidate counts. Filter All slides (180), Training (120), Validation (20), Held-out test (34), or Legacy test (6), or search by ID. The table paginates 24 slides at a time. Each case shows whether saved replay is available. Select a held-out case, e.g. `tumor_078`, or any training/validation/legacy case for live inference.
2. The default review loads a held-out test case with the saved, frozen Greedy C=50%, B=5% queue. Validation cases have saved replay if all validation artifacts exist. Training and legacy cases display the real WSI thumbnail and require live inference; no synthetic or copied predictions appear. The orange/rose boxes are actual model-ranked patch footprints transformed from level-0 coordinates, and the selected window is highlighted. The native patch below the overview is read directly from the original TIFF. Thumbnail zoom is not full-resolution tile streaming.
3. Click **Analysis settings** to select Greedy, Hybrid, Random or Exhaustive and change C or B. The saved queue changes with the selected settings when available; on live-only cases, settings apply to the next explicit live run. The app fixes seed 42 and the Hybrid exploration share at 20%; it does not retune the model or modify frozen results.
4. Click **Run live model**. The Python server loads the actual V2 trained checkpoints, uses the existing MetaSpot `WSIPatchDataset`, `load_model`, `score_patches` and `map_regions` functions, applies single-slide selection with the same seed and sorted slide index within the actual split (preserving the original held-out test seed indices), scores only selected fine patches, and ranks native windows under B using the tissue mask. Random does not run the coarse model; exhaustive scans all fine candidates. The job status updates while inference runs. Only one live job is accepted at a time. No cached scores are used for live prediction. A live result is visibly distinct from saved replay and has its own run ID. If CUDA is unavailable, live execution is disabled; saved results remain available only for supported splits. Live results carry the actual dataset split in their provenance and never enter the frozen experiment tables.
5. Select a window from the paginated priority list or overview; inspect its actual native crop. The crop API serves only windows in the current review queue. Optional **View reference** displays the actual raster tumor mask separately; it is never an input to ranking. For saved results only, ground-truth evaluation counts can be expanded below the notes. No new live lesion metric is fabricated.
6. Mark Flag, Dismiss or Unsure; record notes. A completed review requires an assessment for every displayed window. Reviews are keyed by frozen experiment fingerprint, slide, strategy, C, B and source; a new live run is a separate review. Export JSON with checkpoint hashes, model scores, level-0 coordinates, actual displayed area and reviewer decisions. Browser-local reports are not shared between users. Live job outputs are held in server memory, and disappear when the server stops; export important reviews.
7. The **Experiments** page displays the actual 34-slide primary results, bootstrap intervals, negative review-window counts, measured three-run inference benchmark, and all seven generated figures. Random runtime is explicitly not measured. Export includes the saved patch, lesion-size, review-budget, bootstrap comparison and timing tables.

## Source files used at runtime

- `configs/experiment_v2_frozen.json` and its manifest/checkpoint/source hashes.
- `data/manifests/patches_180slides_split.parquet`, original WSI paths from the manifest, and `data/processed/*_tissue_mask.{png,json}` / `*_tumor_mask.png`.
- `results/training/coarse_v2_optimized/best.pt`, `results/training/fine_v2_optimized/best.pt` (paths obtained from frozen configuration).
- `results/inference/v2/test_selections.parquet`, `test_fine.parquet`, `test_coarse.parquet` (cached replay/check only).
- Optional validation equivalents: `results/inference/v2/val_{selections,fine,coarse}.parquet` and `results/evaluation/v2/val_review_budget/{per_slide.csv,ranked_review_windows.parquet}`. Validation replay is enabled only if all five files exist.
- `results/evaluation/v2/test_review_budget/{summary.csv,size_metrics.csv,per_slide.csv,ranked_review_windows.parquet}`.
- `results/evaluation/v2/test_bootstrap/{recall_confidence_intervals.csv,paired_comparisons.csv}`.
- `results/evaluation/v2/test_live_benchmark/{benchmark_summary.csv,all_runs.csv}`.
- `results/evaluation/v2/test_threshold_095/budget_metrics.csv` and `results/evaluation/v2/figures/*.png`.

No raw dataset, model weights or experiment artifacts are copied into the web app. The API uses the existing files on the GPU host. Missing or incompatible files produce an error rather than synthetic fallback values. The legacy Streamlit dashboards remain untouched.

## Implementation and verification

- `server.py`: loopback HTTP server, validated experiment/artifact access, real image reads, serialized asynchronous local GPU jobs, and runtime provenance.
- `review_engine.py`: deterministic single-slide budget selection and masked tissue-union ranking. `--check` verifies the full library and compares primary cached queues to their corresponding saved split artifacts. The live implementation uses a single DataLoader process (workers=0) for safe local request execution, batch size 32, and one CPU thread. Its individual slide runtime includes ranking and must not be compared directly to the existing benchmark (workers=4, 34 slides, ranking excluded). Different batch grouping can produce small floating-point score or ranking differences.
- `app.js`, `data.js`, `styles.css`, `theme.css`, `index.html`: team UI with real data, native crop, actual budget controls and explicit saved/live provenance.
- `tests/`: isolated synthetic unit tests for selection, area caps, review state, coordinate transforms and export; no test fixtures are served in the app.

Optional developer checks (Node is needed only for JS tests):

```powershell
cd D:\MetaSpot\app
npm run check
npm test
python -m unittest discover -s tests -p "test_*.py"
python -m py_compile server.py review_engine.py
```

JavaScript syntax, five JS tests, seven Python tests and Python compilation were checked in the build environment. Real local WSI/checkpoint integration and browser layout still need verification on the Windows host; that environment's V2 data and GPU are not included in this archive. The `--check` command and a live run in the UI are the next integration checks.

## Research scope and boundaries

The 180-slide study includes 120 training, 20 validation, 34 fresh internal test and 6 excluded legacy test slides. The UI exposes all 180 indexed cases. The Experiments page remains restricted to the 34 fresh held-out test cases; training, validation and legacy live analyses do not modify the official V2 research results. There is no arbitrary file upload or new-slide preprocessing workflow. No data is sent to an external service. The app is a retrospective research prototype, not a clinical tool. Patient-level independence has not been established; lesions are image-derived raster components, not clinical diagnoses, and negative review-window counts are not official CAMELYON16 FROC. Scores are uncalibrated softmax outputs. The recorded test result is descriptive and should not be used to choose a new operating point.

After starting the service, confirm `/api/library` reports 180 slides and split counts of 120/20/34/6, then run the live model on one training or legacy case and one held-out case to verify split routing with real data. Keep the server terminal open; use a separate terminal or the browser for requests.
