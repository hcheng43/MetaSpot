# MetaSpot

**AI-Guided Coarse-to-Fine Detection of Breast Cancer Metastases in Whole-Slide Images**

Columbia University | EECS E6893 — Big Data Analytics

## 1. Project overview

MetaSpot is an academic computational pathology project investigating efficient, AI-guided review of lymph node whole-slide images (WSIs) for breast cancer metastases. The proposed system combines low-resolution screening, high-resolution analysis, and budget-aware region selection. The goal is to study the trade-off between detection sensitivity, reviewed tissue coverage, and computational cost, with particular attention to small lesions.

**Current milestone:** Both ResNet18 models are trained, and the coarse-to-fine pipeline has been evaluated on the four-slide validation set using cached predictions and live GPU inference. At a 20% fine-patch budget, the hybrid strategy detected 282 of 349 positive patches, compared with 287 for exhaustive fine scanning. The measured pipeline time was 21.407 s versus 85.151 s for exhaustive scanning (3.98x speedup in these individual runs). Threshold refinement, lesion-level evaluation, repeated timing trials, internal test-set evaluation, and interactive visualization remain open.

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
      Patch-Level Detection            [validated on development split]
              |
    Lesion Evaluation & Dashboard     [planned]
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

No slide overlaps between splits. Patient-level independence has not been established. The internal test set is reserved for evaluation after model and inference choices are finalized.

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

The validation manifest contains 1,422 coarse patches and 21,026 fine patches. Fine-patch centers are mapped to coarse-patch footprints in level-zero WSI coordinates using slide-specific geometry. The mapping retains unmatched fine patches.

| Mapping outcome | Fine patches |
|---|---:|
| Mapped to a coarse parent | 19,524 |
| Unmapped but retained | 1,502 |
| Total | 21,026 |
| Mapping coverage | 92.86% |

Budgets are allocated independently per slide. Each nonempty slide receives `max(1, floor(budget * candidate_count))` fine patches, capped at its candidate count. Greedy prioritizes inherited coarse scores, with unmapped patches ranked last. Random is a uniform selection baseline. Hybrid assigns approximately 80% of its budget to greedy selection and 20% to uniform exploration among the remaining candidates, including unmapped patches. The exploration fraction and seed are configurable (initial values: 0.2 and 42). Each strategy selects the same number of fine patches for a given budget. The mapping coverage is not detection recall.

## 7. Validation experiments

### Cached prediction replay

All 22,448 validation patches were scored. The fine candidate set contains 349 positive patches. Cached replay compares random, greedy, and hybrid selection at identical per-slide budgets without recomputing all model outputs for each setting. A fixed fine-model score threshold of 0.5 is used. Unselected positive patches count as missed detections.

| Fine budget | Fine patches selected | Random detection recall | Greedy detection recall | Hybrid detection recall |
|---|---:|---:|---:|---:|
| 5% | 1,050 | 5.16% | 75.93% | 75.64% |
| 10% | 2,101 | 10.03% | 77.94% | 77.36% |
| 20% | 4,203 | 16.62% | 80.80% | 80.80% |
| 30% | 6,306 | 24.36% | 81.95% | 81.09% |
| 50% | 10,512 | 40.97% | 81.95% | 81.95% |
| 100% | 21,026 | 82.23% | 82.23% | 82.23% |

All 100% budget selections reproduce exhaustive fine detection. See [budget metrics](docs/experiments/val_replay/budget_metrics.csv) and [per-slide metrics](docs/experiments/val_replay/per_slide_metrics.csv).

### Live inference and runtime

The live pipeline recomputes coarse scores, maps and selects regions, then reads and scores only the selected fine patches. Exhaustive fine scanning uses no coarse model. The detection counts match the cached replay for these configurations.

| Metric | Exhaustive fine | Greedy, 20% | Hybrid, 20% |
|---|---:|---:|---:|
| Coarse evaluations | 0 | 1,422 | 1,422 |
| Fine evaluations | 21,026 | 4,203 | 4,203 |
| Total patch evaluations | 21,026 | 5,625 | 5,625 |
| Selected positive fine patches | 349 | 339 | 339 |
| True positives | 287 | 282 | 282 |
| False positives | 31 | 13 | 12 |
| Selection recall | 100% | 97.13% | 97.13% |
| Detection recall | 82.23% | 80.80% | 80.80% |
| Precision | 90.25% | 95.59% | 95.92% |
| Fine scan savings | 0% | 80.01% | 80.01% |
| Total patch-count savings (proxy) | 0% | 73.25% | 73.25% |
| Pipeline runtime (s) | 85.151 | 19.694 | 21.407 |
| Speedup vs. exhaustive | 1.00x | 4.32x | 3.98x |

Run summaries: [exhaustive](docs/experiments/live/val_exhaustive_b1/summary.csv), [greedy](docs/experiments/live/val_greedy_b0.2/summary.csv), [hybrid](docs/experiments/live/val_hybrid_b0.2/summary.csv). Per-slide results are in the corresponding directories.

These preliminary validation runs show that coarse-guided selection can retain 282/287 (98.26%) of the positive-patch detections made by exhaustive fine scanning while evaluating only about 20% of fine candidates. This is relative retention, not 98.26% absolute sensitivity. Absolute patch-level recall is 80.80%. Hybrid and greedy have identical aggregate detection recall at this budget, with one fewer false positive for hybrid. An additional benefit from exploration has not been established.

Each runtime is from an individual run on the RTX 4080. Timing includes model setup, WSI patch reads, inference, and (where applicable) mapping and selection, but excludes preprocessing, metric calculation, and export. Disk caching and run order can affect timing. Repeated, controlled timing trials are needed before making a general speedup claim. Patch-count savings are a cost proxy, not a measured FLOP or runtime reduction.

### Important failure case

In the hybrid 20% run, all 10 positive fine patches of `tumor_012` were selected but none were classified positive at threshold 0.5. For `tumor_014`, 282 of 339 positive patches were detected. The aggregate recall therefore conceals substantial slide-level variation. Selection cannot recover positives that the fine classifier misses at the chosen threshold. The next experiments should characterize this failure using validation data, investigate threshold/precision trade-offs, and measure lesion-level detection rather than treating patch recall as lesion sensitivity.

## 8. Development environment

| Component | Configuration |
|---|---|
| OS | Windows 11 |
| Python | 3.12.16 |
| GPU | NVIDIA GeForce RTX 4080 (16 GB VRAM) |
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

### Live inference benchmark

```powershell
python -m src.inference.pipeline --strategy exhaustive
python -m src.inference.pipeline --strategy greedy --budget 0.2
python -m src.inference.pipeline --strategy hybrid --budget 0.2
```

Each run saves `summary.csv`, `per_slide.csv`, prediction Parquet files and `run.json` to a distinct directory under `results/pipeline/`. Use `--output-dir` with a fresh directory for additional timing repetitions. The live inference commands default to validation. Do not run the held-out test split until the model, threshold, budget, exploration strategy and evaluation protocol are finalized.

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
|   `-- evaluation/
|       `-- evaluate.py
`-- docs/
    |-- figures/
    `-- experiments/
        |-- patch_statistics.csv
        |-- coarse_v1_history.csv
        |-- fine_v1_history.csv
        |-- val_replay/
        `-- live/
            |-- val_exhaustive_b1/
            |-- val_greedy_b0.2/
            `-- val_hybrid_b0.2/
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
- [ ] Validation threshold analysis and small-lesion failure analysis
- [ ] Controlled repeated runtime measurements and exploration ablation
- [ ] Lesion-level evaluation and held-out test evaluation
- [ ] Interactive visualization interface

## 12. Team

| Member | Responsibilities |
|---|---|
| Eric Cheng | Data acquisition, preprocessing, and development infrastructure |
| Saha Dev Shanmugam | Model development and experimental evaluation |
| Yibo Yu | System integration and interactive visualization |

The team responsibilities above describe the project roles; the present milestone documents the work completed so far, not individual contribution attribution.

## 13. Limitations and disclaimer

This is a small, selected course-project cohort, not the full CAMELYON16 benchmark. Class imbalance, positive patches concentrated on a few slides, coarse mask resolution, possible patient-level dependence, and a small internal test set limit the interpretation of the results. Budget-aware selection has preliminary patch-level validation on four slides, but lesion-level detection, threshold robustness, exploration benefit, and held-out test performance remain unvalidated. The current candidate set is limited to tissue-filtered grid patches. Live runtime comparisons are single-run development measurements and exclude preprocessing. MetaSpot is intended for educational and experimental use, not clinical diagnosis or medical decision-making.
