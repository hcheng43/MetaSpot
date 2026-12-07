# MetaSpot

**AI-Guided Coarse-to-Fine Detection of Breast Cancer Metastases in Whole-Slide Images**

Columbia University | EECS E6893 — Big Data Analytics

## 1. Project overview

MetaSpot is an academic computational pathology project investigating efficient, AI-guided review of lymph node whole-slide images (WSIs) for breast cancer metastases. The proposed system combines low-resolution screening, high-resolution analysis, and budget-aware region selection. The goal is to study the trade-off between detection sensitivity, reviewed tissue coverage, and computational cost, with particular attention to small lesions.

**Current milestone:** The coarse-to-fine inference pipeline, validation threshold study, exploration ablation, internal held-out test evaluation, raster-component evaluation, and repeated GPU timing trials are complete. On six internal test WSIs, at a fixed 20% fine-patch budget and threshold 0.05, hybrid review detected 868/1,146 positive patches and 35/53 raster tumor components, with 3.93× mean pipeline speedup over exhaustive fine review. Greedy detected 907/1,146 positive patches and 46/53 components with 4.00× speedup at the same budget. The Streamlit retrospective dashboard has been launched successfully on the project host. These findings support selective review as an efficiency trade-off, not clinical equivalence; hybrid exploration did not consistently improve detection.

## 2. System architecture

```text
CAMELYON16 Whole-Slide Images
              |
       Data Preprocessing              [complete]
              |
     Multi-Resolution Manifest         [complete]
              |
      Coarse Model (~5x)               [trained]
              |
   Spatial Mapping & Budget Selection  [implemented]
              |
       Fine Model (~20x)               [trained; selected patches only]
              |
      Patch-Level Detection            [evaluated on validation and internal test]
              |
    Component Evaluation & Dashboard  [implemented]
```

Ground-truth tumor annotations are used to construct supervised labels and evaluate performance. Region selection uses geometry and coarse-model scores, not ground-truth labels or fine-model scores. The live pipeline reads and scores only the selected fine patches. Exhaustive fine scanning reads and scores all fine candidates in the tissue-filtered manifest.

## 3. Dataset and preprocessing

The project uses the publicly available [CAMELYON16 dataset](https://camelyon16.grand-challenge.org/). Raw data are hosted at `s3://camelyon-dataset/CAMELYON16/` and are excluded from Git.

The current experimental cohort is a subset of the labeled CAMELYON16 training data: `normal_001`–`normal_015`, `tumor_001`–`tumor_014`, and `tumor_091`. It contains 15 normal and 15 tumor WSIs, occupying approximately 51.56 GiB of raw TIFF storage. The official challenge test set has not been used.

The preprocessing pipeline supports automatic slide discovery, selected-slide processing, OpenSlide region reading, XML polygon parsing (including exclusions), tissue and tumor masks, and multi-resolution patch metadata generation. It stores patch coordinates and labels in Parquet rather than exporting individual patch images.

| Parameter | Configuration |
|---|---|
| Patch size | 256 × 256 pixels |
| Tissue mask downsample | 32× for the current cohort |
| Minimum tissue coverage | 20% |
| Coarse target resolution | 2.0 µm/pixel (~5×) |
| Fine target resolution | 0.5 µm/pixel (~20×) |
| Positive patch label | Nonzero overlap with rasterized tumor mask |

### Dataset expansion and validation

| Stage | WSIs | Patches |
|---|---:|---:|
| Initial pilot | 2 | 6,827 |
| Batch processing test | 10 | 58,211 |
| Current cohort | 30 | 202,782 |

The batch preprocessing regression test reproduced all 6,827 original patch records exactly. The expanded 30-slide manifest preserved all 58,211 records from the 10-slide dataset, contained no duplicate patch IDs, and included both coarse and fine positive patches for every tumor slide. All 90 sampled image reads succeeded. For the 15 tumor slides, mean annotated tumor-pixel retention by the tissue mask was approximately 99.90%, with a minimum of 98.87%. Retention is measured at the mask resolution and is not lesion-level detection sensitivity.

| Scale | Negative | Positive | Total |
|---|---:|---:|---:|
| Coarse | 12,529 | 501 | 13,030 |
| Fine | 184,044 | 5,708 | 189,752 |
| **Total** | **196,573** | **6,209** | **202,782** |

Positive patches represent approximately 3.06% of the manifest and are concentrated in a few tumor slides.

### Pilot visualizations

| Original WSI | Tumor annotation overlay |
|---|---|
| ![Original WSI](docs/figures/tumor_091_thumbnail.png) | ![Annotation overlay](docs/figures/tumor_091_overlay.png) |

| Tissue masks | Tumor masks |
|---|---|
| ![Tumor slide tissue mask](docs/figures/tumor_091_tissue_preview.png) | ![Tumor slide tumor mask](docs/figures/tumor_091_tumor_mask_preview.png) |
| ![Normal slide tissue mask](docs/figures/normal_001_tissue_preview.png) | ![Normal slide tumor mask](docs/figures/normal_001_tumor_mask_preview.png) |

Initial pilot statistics: [patch_statistics.csv](docs/experiments/patch_statistics.csv).

## 4. Fixed dataset split

The [slide-level split configuration](configs/slide_splits.csv) is shared by both model resolutions. Previously used pilot and batch-test slides are assigned to training. The split was selected using slide labels and patch distributions, not model predictions.

| Split | Normal | Tumor | WSIs | Coarse patches | Fine patches | All patches |
|---|---:|---:|---:|---:|---:|---:|
| Training | 10 | 10 | 20 | 8,653 | 125,497 | 134,150 |
| Validation | 2 | 2 | 4 | 1,422 | 21,026 | 22,448 |
| Internal test | 3 | 3 | 6 | 2,955 | 43,229 | 46,184 |
| **Total** | **15** | **15** | **30** | **13,030** | **189,752** | **202,782** |

No slide overlaps between splits. Patient-level independence has not been established. The internal test set was evaluated after the primary model and inference configuration was fixed on validation data. It is an internal slide-disjoint holdout, not the official CAMELYON16 challenge test set.

## 5. Trained patch classifiers

Both classifiers are binary ResNet18 networks. The PyTorch dataset dynamically reads WSI regions using OpenSlide and applies ImageNet normalization. Training uses inverse-frequency weighted random sampling with replacement; validation retains the original class distribution. The training script supports CUDA mixed precision, AdamW, cross-entropy loss, and checkpoint selection by validation average precision (AP).

| Metric / configuration | Coarse (~5x) | Fine (~20x) |
|---|---:|---:|
| Training patches | 8,653 | 125,497 |
| Validation patches | 1,422 | 21,026 |
| Epochs completed | 10 | 3 |
| Best epoch (by validation AP) | 2 | 3 |
| Training loss at best epoch | 0.004219 | 0.005839 |
| Validation loss | 0.056402 | 0.024352 |
| Validation AP | **0.763495** | **0.889882** |
| Validation ROC-AUC | 0.940445 | 0.974787 |
| Peak allocated GPU memory | 0.672 GiB | 0.672 GiB |

The initial training commands use ImageNet initialization, batch size 32, seed 42, and learning rates `1e-4` (coarse) and `5e-5` (fine). The training histories are available in [coarse_v1_history.csv](docs/experiments/coarse_v1_history.csv) and [fine_v1_history.csv](docs/experiments/fine_v1_history.csv). Coarse validation AP declined to 0.3250 at epoch 10; fine AP at epochs 1 and 3 was nearly identical. Both best checkpoints were loaded successfully. These metrics are patch-level results from four validation slides; the two resolutions have different patch populations and their AP values are not a direct measure of end-to-end detection improvement.

## 6. Spatial mapping and region selection

The validation manifest contains 1,422 coarse patches and 21,026 fine patches; the internal test manifest contains 2,955 coarse patches and 43,229 fine patches. Fine-patch centers are mapped to coarse-patch footprints in level-zero WSI coordinates using slide-specific geometry. The mapping retains unmatched fine patches.

| Mapping outcome | Validation | Internal test |
|---|---:|---:|
| Mapped to a coarse parent | 19,524 | 39,703 |
| Unmapped but retained | 1,502 | 3,526 |
| Total | 21,026 | 43,229 |
| Mapping coverage | 92.86% | 91.84% |

Budgets are allocated independently per slide. Each nonempty slide receives `max(1, floor(budget * candidate_count))` fine patches, capped at its candidate count. Greedy prioritizes inherited coarse scores, with unmapped patches ranked last. Random is a uniform selection baseline. Hybrid assigns approximately 80% of its budget to greedy selection and 20% to uniform exploration among the remaining candidates, including unmapped patches. The exploration fraction and seed are configurable (initial values: 0.2 and 42). Each strategy selects the same number of fine patches for a given budget. The mapping coverage is not detection recall.

## 7. Experimental results

### 7.1 Validation and frozen configuration

Threshold 0.5 was the initial development operating point. For hybrid review at 20% fine budget, the threshold sweep gave the following representative results (349 positive fine candidates):

| Fine score threshold | True positives | False positives | Patch recall | Patch precision |
|---:|---:|---:|---:|---:|
| 0.5 | 282 | 12 | 80.80% | 95.92% |
| 0.2 | 289 | 17 | 82.81% | 94.44% |
| 0.1 | 293 | 25 | 83.95% | 92.14% |
| 0.05 | 296 | 31 | 84.81% | 90.52% |
| 0.01 | 302 | 65 | 86.53% | 82.29% |
| 0.001 | 314 | 246 | 89.97% | 56.07% |

Threshold 0.3 was also evaluated; its complete CSV is included in the threshold study. Threshold 0.05 was chosen as a validation operating point balancing patch recall and precision (a provisional 90% hybrid precision criterion), and recovered the raster component in `tumor_012` that was missed at 0.5. Only two of its ten positive fine patches were detected at the new threshold; this remains a difficult slide. Softmax scores are not calibrated probabilities.

Exploration ablation used the same validation slides, threshold 0.05, 20% fine budget, and paired seeds 42–46. Each row is the mean across five selection runs, not five independent patient cohorts.

| Exploration fraction | Mean true positives | Mean patch recall | Mean patch precision | Mean unmapped patches selected |
|---:|---:|---:|---:|---:|
| 0% (greedy) | 296.0 | 84.81% | 88.89% | 0.0 |
| 10% | 296.8 | 85.04% | 88.97% | 37.4 |
| 20% | 297.0 | 85.10% | 90.38% | 76.0 |
| 40% | 291.0 | 83.38% | 89.54% | 134.6 |

The 20% exploration setting gave the highest mean validation recall and precision among the tested fractions, but the gain over greedy was small. No statistical significance or general benefit is established.

**Primary configuration, fixed before internal test inference:** coarse checkpoint epoch 2; fine checkpoint epoch 3; per-slide fine budget 0.2; hybrid exploration fraction 0.2; fine score threshold 0.05; seed 42; inference batch size 32. Greedy, uniform random, and exhaustive fine review serve as comparators. Additional test budgets are descriptive sensitivity analyses, not a search for a new operating point.

### 7.2 Validation operating point

| Metric | Random | Greedy | Hybrid | Exhaustive |
|---|---:|---:|---:|---:|
| Fine budget | 20% | 20% | 20% | 100% |
| Fine patches reviewed | 4,203 | 4,203 | 4,203 | 21,026 |
| True positives | 61 | 296 | 296 | 302 |
| False positive patches | 20 | 37 | 31 | 90 |
| Patch recall | 17.48% | 84.81% | 84.81% | 86.53% |
| Patch precision | 75.31% | 88.89% | 90.52% | 77.04% |
| Raster components detected | 5/6 | 6/6 | 6/6 | 6/6 |

Hybrid retained 296/302 (98.01%) of exhaustive true-positive patch detections while reviewing 80.01% fewer fine patches. Absolute patch recall was 84.81%, not 98.01%. At threshold 0.5 all four strategies detected only five of six raster components.

### 7.3 Internal held-out test results

The six test WSIs contain 43,229 fine candidates, including 1,146 positive patches. The model checkpoints and primary inference configuration were not adjusted using the test results.

| Metric | Random | Greedy | Hybrid | Exhaustive |
|---|---:|---:|---:|---:|
| Fine budget | 20% | 20% | 20% | 100% |
| Fine patches reviewed | 8,644 | 8,644 | 8,644 | 43,229 |
| Coarse patches evaluated | 0 | 2,955 | 2,955 | 0 |
| Total model patch evaluations | 8,644 | 11,599 | 11,599 | 43,229 |
| Selected positive patches | 238 | 1,042 | 981 | 1,146 |
| True positives | 209 | 907 | 868 | 960 |
| False positive patches | 63 | 129 | 102 | 311 |
| Selection recall | 20.77% | 90.92% | 85.60% | 100% |
| Patch recall | 18.24% | 79.14% | 75.74% | 83.77% |
| Patch precision | 76.84% | 87.55% | 89.48% | 75.53% |
| Fine patch-count reduction | 80.00% | 80.00% | 80.00% | 0% |
| Total patch-count reduction (proxy) | 80.00% | 73.17% | 73.17% | 0% |
| Raster components selected | 33/53 | 48/53 | 38/53 | 53/53 |
| Raster components detected | 26/53 | 46/53 | 35/53 | 52/53 |
| Raster component recall | 49.06% | 86.79% | 66.04% | 98.11% |

Hybrid retained 868/960 (90.42%) of exhaustive true-positive patch detections, but only 35/53 raster components were detected. At the same fine budget, greedy detected 39 more positive patches and 11 more raster components, with 27 additional false-positive patches. The hybrid strategy did not generalize as a consistent improvement over greedy.

**Descriptive test budget sweep** (fixed threshold 0.05 and seed 42):

| Fine budget | Random patch recall | Greedy patch recall | Hybrid patch recall |
|---:|---:|---:|---:|
| 5% | 4.45% | 28.10% | 24.26% |
| 10% | 8.81% | 53.32% | 44.59% |
| 20% | 18.24% | 79.14% | 75.74% |
| 30% | 27.84% | 82.02% | 81.06% |
| 50% | 44.68% | 82.81% | 82.81% |
| 100% | 83.77% | 83.77% | 83.77% |

At 100% all strategies reproduce exhaustive detection. Unselected positive patches count as false negatives. Exhaustive means all tissue-filtered fine candidates, not every pixel of a WSI.

### 7.4 Raster component detection and failure analysis

The component proxy uses 8-connected components of rasterized tumor masks at the stored mask resolution. A component is selected if at least one selected fine-patch footprint overlaps it, and detected if at least one overlapping selected patch exceeds the score threshold. This is not a count of clinically verified lesions, official CAMELYON16 FROC, or a clinical diagnostic metric. False positives remain patch counts. Components need not correspond one-to-one to XML polygons or separate biological lesions.

| Test tumor slide | Raster components | Random detected | Greedy detected | Hybrid detected | Exhaustive detected |
|---|---:|---:|---:|---:|---:|
| tumor_010 | 3 | 0 | 0 | 0 | 3 |
| tumor_011 | 46 | 22 | 43 | 32 | 45 |
| tumor_013 | 4 | 4 | 3 | 3 | 4 |
| **Total** | **53** | **26** | **46** | **35** | **52** |

On `tumor_010`, every 20% strategy failed to detect any component despite exhaustive review detecting all three. For hybrid overall, 15 of 18 missed components had no selected overlapping fine candidate, and three were selected but not detected. Selection was therefore the larger source of component misses in this test configuration. Component counts are dominated by `tumor_011`, so aggregate recall is sensitive to that slide. These failure cases should remain visible in the report and dashboard; the test results are not used to retune the reported configuration.

### 7.5 Repeated live GPU benchmarks

All timed runs used the fixed threshold, batch size, checkpoints and seed on the RTX 4080 / NVMe SSD host. Three runs per strategy per split were performed with cyclically rotated strategy order. Detection counts matched cached replay in all 18 runs. Time includes model setup, WSI reads, inference, and mapping/selection where applicable; it excludes initial preprocessing, metric calculation and file export.

| Split | Strategy | Run 1 (s) | Run 2 (s) | Run 3 (s) | Mean ± sample SD (s) | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Validation | Exhaustive | 81.93 | 77.45 | 77.83 | 79.07 ± 2.48 | 1.00× |
| Validation | Greedy | 17.61 | 16.45 | 18.39 | 17.48 ± 0.97 | 4.52× |
| Validation | Hybrid | 18.11 | 18.80 | 19.35 | 18.75 ± 0.62 | 4.22× |
| Internal test | Exhaustive | 158.99 | 159.31 | 162.06 | 160.12 ± 1.69 | 1.00× |
| Internal test | Greedy | 39.06 | 40.46 | 40.62 | 40.05 ± 0.86 | 4.00× |
| Internal test | Hybrid | 40.77 | 40.12 | 41.40 | 40.76 ± 0.64 | 3.93× |

Mean hybrid runtime reductions are 76.28% (validation) and 74.54% (test). Disk caching and shared-host activity can still affect wall-clock time; this is not a claim about physical scanner acquisition time. Patch-count reduction is a cost proxy, not measured FLOP reduction. The random baseline is replay-only; no live timing is reported for it.

### 7.6 Interactive dashboard

The Streamlit interface in `src/dashboard/app.py` reads stored validation and internal-test outputs. It presents strategy comparisons, budget-recall curves, repeated timing tables, original WSI thumbnails, coarse score heatmaps, fine review maps, optional ground-truth overlays, and per-slide failure analysis. Fine scores of unselected patches are hidden in the review view. The interface is retrospective, read-only, and does not run new inference or perform test-set tuning. The dashboard was launched successfully on the project host; full interaction and cross-machine testing are not established by that launch alone.

The compact result archive is organized under `docs/experiments/final/` (evaluation CSVs and repeated run summaries/configuration). Initial threshold-0.5 development results remain in `docs/experiments/val_replay/` and `docs/experiments/live/` for provenance. The dashboard itself reads local `results/` and `data/` files, not just the compact GitHub archive.

## 8. Development environment

| Component | Configuration |
|---|---|
| OS | Windows 11 |
| Python | 3.12.16 |
| GPU | NVIDIA GeForce RTX 4080 (16 GB VRAM) |
| Storage | SK hynix PC801 1 TB NVMe SSD (project on D:) |
| PyTorch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| WSI processing | OpenSlide, OpenCV |
| Metadata | Pandas, Apache Parquet |
| Evaluation | scikit-learn |
| Remote development | Tailscale, SSH, VS Code |

The checked-in requirements target a Windows CUDA environment. Use the existing shared environment on the GPU host if available. On a new Windows CUDA environment, run from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

## 9. Reproduce the experiments

The following commands are for reproducing the experiment on a machine with the raw WSI files and annotations. On the existing GPU host, the data and generated manifests are already available under `D:\MetaSpot`; do not re-download or overwrite shared outputs while another experiment is running.

### Acquire the cohort (only if missing)

```powershell
New-Item -ItemType Directory -Force data/raw, data/annotations | Out-Null
$bucket = 's3://camelyon-dataset/CAMELYON16'
foreach ($i in 1..15) {
    $id = 'normal_{0:D3}' -f $i
    if (-not (Test-Path "data/raw/$id.tif")) {
        aws s3 cp "$bucket/images/$id.tif" "data/raw/$id.tif" --no-sign-request --region us-west-2
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $id" }
    }
}
foreach ($i in ((1..14) + @(91))) {
    $id = 'tumor_{0:D3}' -f $i
    if (-not (Test-Path "data/raw/$id.tif")) {
        aws s3 cp "$bucket/images/$id.tif" "data/raw/$id.tif" --no-sign-request --region us-west-2
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $id" }
    }
    if (-not (Test-Path "data/annotations/$id.xml")) {
        aws s3 cp "$bucket/annotations/$id.xml" "data/annotations/$id.xml" --no-sign-request --region us-west-2
        if ($LASTEXITCODE -ne 0) { throw "Annotation download failed: $id" }
    }
}
```

Check file integrity before using any previously downloaded files.

### Preprocessing and split

```powershell
python src/data/tissue_mask.py
python src/data/tumor_mask.py
python src/data/patch_extraction.py --output data/manifests/patches_30slides.parquet
python src/data/create_split.py
```

These commands generate the training input `data/manifests/patches_30slides_split.parquet`. The shared GPU host already contains the verified manifest.

### Model training

The following training commands are for a fresh reproduction. The existing GPU host already has both best checkpoints at `results/training/coarse_v1/best.pt` and `results/training/fine_v1/best.pt`. Do not overwrite completed runs.

```powershell
python src/data/wsi_dataset.py
python -m src.training.train --scale coarse --smoke
python -m src.training.train --scale fine --smoke
python -m src.training.train --scale coarse --epochs 10 --batch-size 32 --lr 0.0001 --pretrained
python -m src.training.train --scale fine --epochs 3 --batch-size 32 --lr 0.00005 --pretrained
```

Training writes `history.csv` and `best.pt` under `results/training/<scale>_v1/`. The output directory must not already exist. ImageNet weights may be downloaded on first use. GPU seeds do not guarantee bitwise-identical training results across systems. For additional training trials use a separate `--output` directory; the current live pipeline expects the original checkpoint paths.

### Validation replay

Run these commands from the repository root after the trained checkpoints and split manifest are available. The following outputs already exist on the GPU host; use fresh output paths or reuse the saved results rather than overwriting them.

```powershell
python -m src.inference.predict --scale coarse --smoke
python -m src.inference.predict --scale fine --smoke
python -m src.inference.predict --scale coarse
python -m src.inference.predict --scale fine
python -m src.inference.region_mapping
python -m src.inference.budget_selection
python -m src.evaluation.evaluate
```

The inference scripts save validation Parquet files in `results/inference/`. The evaluation script writes aggregate and per-slide CSV files under `results/evaluation/val_v1/`. By default these commands use the validation split and refuse to overwrite existing results.

### Validation threshold study and exploration ablation

After the initial validation replay, run the threshold study using fresh output directories:

```powershell
foreach ($t in @(0.3, 0.2, 0.1, 0.05, 0.01, 0.001)) {
    python -m src.evaluation.evaluate --threshold $t --output-dir "results/evaluation/val_threshold_$t"
    if ($LASTEXITCODE -ne 0) { throw "Threshold evaluation failed" }
}
foreach ($e in @(0, 0.1, 0.2, 0.4)) {
    foreach ($s in @(42, 43, 44, 45, 46)) {
        $sel = "results/inference/ablation_e${e}_s${s}.parquet"
        $out = "results/evaluation/val_ablation_e${e}_s${s}"
        python -m src.inference.budget_selection --budgets 0.2 1.0 --exploration $e --seed $s --output $sel
        if ($LASTEXITCODE -ne 0) { throw "Selection failed" }
        python -m src.evaluation.evaluate --threshold 0.05 --selections $sel --output-dir $out
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
    }
}
python -m src.evaluation.lesion_evaluation --split val --budget 0.2 --thresholds 0.5 0.05
```

### Held-out evaluation (frozen configuration only)

```powershell
python -m src.inference.predict --split test --scale coarse
python -m src.inference.predict --split test --scale fine
python -m src.inference.region_mapping --split test
python -m src.inference.budget_selection --split test --exploration 0.2 --seed 42
python -m src.evaluation.evaluate --split test --threshold 0.05
python -m src.evaluation.lesion_evaluation --split test --budget 0.2 --thresholds 0.05
```

Full fine scoring is needed for the exhaustive reference and retrospective replay, but not for live selective inference. Inspect the test outputs without changing the primary settings.

### Repeated live inference benchmarks

```powershell
$methods = @("exhaustive", "greedy", "hybrid")
foreach ($split in @("val", "test")) {
    foreach ($i in 0..2) {
        foreach ($j in 0..2) {
            $strategy = $methods[($i + $j) % 3]
            $out = "results/pipeline/${split}_benchmark_v1/${strategy}_run$($i+1)"
            python -m src.inference.pipeline --split $split --strategy $strategy --budget 0.2 --exploration 0.2 --seed 42 --threshold 0.05 --batch-size 32 --output-dir $out
            if ($LASTEXITCODE -ne 0) { throw "Benchmark failed" }
        }
    }
}
```

Each run saves `summary.csv`, `per_slide.csv`, prediction Parquet files and `run.json` to a distinct directory. Existing outputs are protected; do not rerun these commands over completed directories. Use fresh paths for new experiments.

### Launch the dashboard

Run on the host with the existing WSI files and saved results:

```powershell
python -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://localhost:8501` in a browser on the host. For remote viewing, use an authorized SSH local port forward or the VS Code Remote-SSH Ports panel rather than exposing the service publicly. On a new installation, generate the expected `results/` files before starting the dashboard.

## 10. Repository layout

```text
MetaSpot/
|-- README.md
|-- requirements.txt
|-- requirements-lock.txt
|-- configs/
|   `-- slide_splits.csv
|-- src/
|   |-- data/
|   |   |-- annotations.py
|   |   |-- visualize.py
|   |   |-- tissue_mask.py
|   |   |-- tumor_mask.py
|   |   |-- patch_extraction.py
|   |   |-- slide_selection.py
|   |   |-- create_split.py
|   |   `-- wsi_dataset.py
|   |-- training/
|   |   `-- train.py
|   |-- inference/
|   |   |-- predict.py
|   |   |-- region_mapping.py
|   |   |-- budget_selection.py
|   |   `-- pipeline.py
|   |-- evaluation/
|   |   |-- evaluate.py
|   |   `-- lesion_evaluation.py
|   `-- dashboard/
|       `-- app.py
`-- docs/
    |-- figures/
    `-- experiments/
        |-- patch_statistics.csv
        |-- coarse_v1_history.csv
        |-- fine_v1_history.csv
        |-- val_replay/
        |-- live/
        `-- final/
            |-- evaluation/
            `-- pipeline/
```

Raw images, generated masks, Parquet manifests, virtual environments, model weights, and runtime outputs are kept outside version control. Selected compact experiment CSVs are tracked under `docs/experiments/`. Team members with authorized host access can reuse the data and checkpoints directly.

## 11. Project progress

- [x] GPU and remote development infrastructure
- [x] WSI annotation parsing and visualization
- [x] Tissue and tumor mask generation
- [x] Batch multi-resolution patch manifest generation
- [x] 30-slide dataset expansion and data quality checks
- [x] Fixed slide-level train/validation/internal-test split
- [x] Dynamic WSI patch dataset and weighted sampler
- [x] Initial coarse-resolution ResNet18 training
- [x] Initial fine-resolution ResNet18 training
- [x] Patch inference and coarse-to-fine coordinate mapping
- [x] Budget-aware greedy, random, and hybrid selection
- [x] Cached validation comparison and live inference integration
- [x] Initial live validation runtime benchmark
- [x] Validation threshold analysis and slide-level failure analysis
- [x] Repeated runtime measurements and exploration ablation
- [x] Raster component evaluation and internal held-out test evaluation
- [x] Interactive visualization implementation and local launch
- [ ] Final report and presentation

## 12. Team

| Member | Responsibilities |
|---|---|
| Eric Cheng | Data acquisition, preprocessing, and development infrastructure |
| Saha Dev Shanmugam | Model development and experimental evaluation |
| Yibo Yu | System integration and interactive visualization |

The team responsibilities above describe the project roles; the present milestone documents the work completed so far, not individual contribution attribution.

## 13. Limitations and disclaimer

This is a small, selected course-project cohort, not the full CAMELYON16 benchmark. Slide-level independence does not establish patient-level independence. Class imbalance, concentrated positive patches and raster components, coarse mask resolution, and only six internal test WSIs limit generalization. Threshold selection and ablation use four validation slides, including only two tumor slides; paired random seeds measure selection variability, not independent-cohort uncertainty. The held-out results show a clear efficiency–detection trade-off, especially for hybrid component recall and the missed `tumor_010` case. The component metric is a mask-overlap proxy, not official lesion-level sensitivity or FROC. The candidate set is limited to tissue-filtered grid patches. Live timing excludes preprocessing and export, and measures software inference on existing digitized slides, not physical scanning. Model scores are uncalibrated. No clinical equivalence, diagnostic safety, or statistical superiority is established. MetaSpot is intended for educational and experimental use, not clinical diagnosis or medical decision-making.
