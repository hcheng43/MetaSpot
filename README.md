# MetaSpot

**AI-Guided Coarse-to-Fine Detection of Breast Cancer Metastases in Whole-Slide Images**

Columbia University | EECS E6893 — Big Data Analytics

## 1. Project overview

MetaSpot is an academic computational pathology project investigating efficient, AI-guided review of lymph node whole-slide images (WSIs) for breast cancer metastases. The proposed system combines low-resolution screening, high-resolution analysis, and budget-aware region selection. The goal is to study the trade-off between detection sensitivity, reviewed tissue coverage, and computational cost, with particular attention to small lesions.

**Current milestone:** 30 WSIs have been preprocessed and split into training, validation, and internal test sets. The initial coarse-resolution ResNet18 classifier has completed training. Fine-resolution training and budget-aware inference are next steps; the full end-to-end detection system has not yet been evaluated.

## 2. System architecture

```text
CAMELYON16 Whole-Slide Images
              |
       Data Preprocessing              [complete]
              |
     Multi-Resolution Manifest         [complete]
              |
      Coarse Model (~5x)               [initial model trained]
              |
   Budget-Aware Region Selection       [planned]
              |
       Fine Model (~20x)               [planned]
              |
    Evaluation & Visualization         [planned]
```

Ground-truth tumor annotations are used to construct supervised labels and evaluate performance. They must not be used for inference-time region selection.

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

## 5. Initial coarse model

The current classifier is a binary ResNet18 trained on coarse patches. The PyTorch dataset dynamically reads WSI regions using OpenSlide and applies ImageNet normalization. Training uses inverse-frequency weighted random sampling with replacement; validation uses the original class distribution. The training script supports CUDA mixed precision, AdamW, and checkpoint selection by validation average precision (AP).

Initial run configuration: ImageNet initialization, batch size 32, learning rate `1e-4`, 10 epochs, random seed 42, single-process data loading, and cross-entropy loss.

| Metric | Best validation-AP checkpoint |
|---|---:|
| Best epoch | 2 of 10 |
| Training loss | 0.004219 |
| Validation loss | 0.056402 |
| Validation AP | **0.763495** |
| Validation ROC-AUC | **0.940445** |
| Peak allocated GPU memory | 0.672 GiB |

The complete training log is available in [coarse_v1_history.csv](docs/experiments/coarse_v1_history.csv). Validation AP declined to 0.3250 at epoch 10, suggesting training instability or overfitting. The selected checkpoint is the best-validation-AP model rather than the last epoch. These are patch-level validation metrics from four slides, not independent test results or clinical validation.

## 6. Development environment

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

## 7. Reproduce the data and train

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

```powershell
python src/data/wsi_dataset.py
python -m src.training.train --scale coarse --smoke
python -m src.training.train --scale coarse --epochs 10 --batch-size 32 --lr 0.0001 --pretrained --output results/training/coarse_reproduction
```

The training command writes `history.csv` and the best-AP `best.pt` to the specified output directory, which must not already exist. ImageNet weights may be downloaded on first use. The original completed run is stored locally in `results/training/coarse_v1/`. Do not overwrite it. GPU seeds do not guarantee bitwise-identical training results across systems.

## 8. Repository layout

```text
MetaSpot/
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── configs/
│   └── slide_splits.csv
├── src/
│   ├── data/
│   │   ├── annotations.py
│   │   ├── visualize.py
│   │   ├── tissue_mask.py
│   │   ├── tumor_mask.py
│   │   ├── patch_extraction.py
│   │   ├── slide_selection.py
│   │   ├── create_split.py
│   │   └── wsi_dataset.py
│   └── training/
│       └── train.py
└── docs/
    ├── figures/
    └── experiments/
        ├── patch_statistics.csv
        └── coarse_v1_history.csv
```

Raw images, generated masks, Parquet manifests, virtual environments, model weights, and runtime outputs are kept outside version control. Team members with authorized host access can reuse the data and checkpoints directly.

## 9. Project progress

- [x] GPU and remote development infrastructure
- [x] WSI annotation parsing and visualization
- [x] Tissue and tumor mask generation
- [x] Batch multi-resolution patch manifest generation
- [x] 30-slide dataset expansion and data quality checks
- [x] Fixed slide-level train/validation/internal-test split
- [x] Dynamic WSI patch dataset and weighted sampler
- [x] Initial coarse-resolution ResNet18 training
- [ ] Fine-resolution ResNet18 training
- [ ] Coarse-to-fine coordinate mapping and budget-aware region selection
- [ ] Exploration strategy and small-lesion coverage analysis
- [ ] Independent test evaluation, including lesion-level metrics and computational cost
- [ ] Interactive visualization interface

## 10. Team

| Member | Responsibilities |
|---|---|
| Eric Cheng | Data acquisition, preprocessing, and development infrastructure |
| Saha Dev Shanmugam | Model development and experimental evaluation |
| Yibo Yu | System integration and interactive visualization |

The team responsibilities above describe the project roles; the present milestone documents the work completed so far, not individual contribution attribution.

## 11. Limitations and disclaimer

This is a small, selected course-project cohort, not the full CAMELYON16 benchmark. Class imbalance, positive patches concentrated on a few slides, coarse mask resolution, possible patient-level dependence, and a small internal test set limit the interpretation of the results. Full-slide lesion detection and the proposed budget-aware strategy remain unvalidated. MetaSpot is intended for educational and experimental use, not clinical diagnosis or medical decision-making.
