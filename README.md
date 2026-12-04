# MetaSpot

**AI-Guided Coarse-to-Fine Detection of Breast Cancer Metastases in Whole-Slide Images**

Columbia University | EECS E6893 — Big Data Analytics

## 1. Project Overview

MetaSpot is a computational pathology research project designed to investigate efficient, AI-guided review of whole-slide images (WSIs) for breast cancer metastases in lymph nodes.

The proposed system combines coarse-resolution screening, fine-resolution analysis, and budget-aware region selection to prioritize suspicious tissue regions while maintaining coverage of potentially overlooked small lesions.

The project aims to evaluate the trade-off between lesion detection sensitivity, tissue review coverage, and computational cost.

## 2. System Architecture

```text
CAMELYON16 Whole-Slide Images
              |
       Data Preprocessing
              |
     Multi-Resolution Manifest
              |
      Coarse Model (~5x)
              |
   Budget-Aware Region Selection
              |
       Fine Model (~20x)
              |
    Evaluation & Visualization
```

The data preprocessing pipeline has been implemented and tested on two pilot slides. Model training, region selection, evaluation, and interface development are planned next steps.

## 3. Dataset

The project uses the publicly available CAMELYON16 dataset, which contains digitized lymph node tissue slides and expert annotations of metastatic breast cancer regions.

Current pilot dataset:

| Slide | Type |
|---|---|
| tumor_091 | Tumor |
| normal_001 | Normal |

Dataset source: https://camelyon16.grand-challenge.org/

AWS S3 bucket: `s3://camelyon-dataset/CAMELYON16/`

Raw whole-slide images are not included in this repository.

## 4. Data Preprocessing Pipeline

The implemented preprocessing pipeline includes:

- Whole-slide image reading using OpenSlide.
- Multi-resolution pyramid inspection and coordinate mapping.
- XML polygon annotation parsing.
- Tumor and exclusion region processing.
- Tissue mask generation using image processing techniques.
- Ground-truth tumor mask generation.
- Multi-resolution patch coordinate extraction.
- Tissue coverage filtering and patch label generation.
- Parquet-based patch manifest construction.

Image patches are represented by metadata rather than individually stored image files, allowing subsequent model training to load patches directly from the original whole-slide images.

Ground-truth tumor annotations are used for supervised labels and evaluation, not for inference-time region selection.

## 5. Preprocessing Results

### Original Whole-Slide Image

![Original WSI](docs/figures/tumor_091_thumbnail.png)

### Tumor Annotation Visualization

![Tumor Annotation Overlay](docs/figures/tumor_091_overlay.png)

### Tissue Mask — Tumor Slide

![Tumor Tissue Mask](docs/figures/tumor_091_tissue_preview.png)

### Tissue Mask — Normal Slide

![Normal Tissue Mask](docs/figures/normal_001_tissue_preview.png)

### Ground-Truth Tumor Mask

![Tumor Mask](docs/figures/tumor_091_tumor_mask_preview.png)

### Normal Slide Mask Verification

![Normal Mask](docs/figures/normal_001_tumor_mask_preview.png)

## 6. Pilot Patch Statistics

| Slide | Resolution | Negative | Positive | Total |
|---|---|---:|---:|---:|
| normal_001 | Coarse | 157 | 0 | 157 |
| normal_001 | Fine | 2,214 | 0 | 2,214 |
| tumor_091 | Coarse | 255 | 31 | 286 |
| tumor_091 | Fine | 3,885 | 285 | 4,170 |
| **Total** | | **6,511** | **316** | **6,827** |

- Coarse patches: 443
- Fine patches: 6,384
- Positive patch ratio: 4.63%
- Patch size: 256 × 256 pixels
- Minimum tissue coverage: 20%
- Annotated tumor mask retention on the pilot tumor slide: 100% at the current mask resolution

Detailed statistics are available in `docs/experiments/patch_statistics.csv`.

These results validate the initial preprocessing workflow and do not represent model performance or clinical validation.

## 7. Development Environment

| Component | Configuration |
|---|---|
| Operating System | Windows 11 |
| Python | 3.12.16 |
| GPU | NVIDIA GeForce RTX 4080 |
| GPU Memory | 16 GB |
| PyTorch | 2.11.0 |
| CUDA | 12.8 |
| WSI Processing | OpenSlide |
| Image Processing | OpenCV |
| Data Processing | NumPy, Pandas |
| Metadata Storage | Apache Parquet |
| Visualization | Matplotlib |
| Remote Development | Tailscale, SSH, VS Code |

## 8. Installation

The current dependency configuration targets a Windows-based NVIDIA CUDA environment.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Non-CUDA platforms may require an alternative PyTorch installation.

## 9. Running the Preprocessing Pipeline

Run the following commands from the repository root.

### Download Pilot Data

```bash
aws s3 cp s3://camelyon-dataset/CAMELYON16/images/tumor_091.tif data/raw/tumor_091.tif --no-sign-request --region us-west-2

aws s3 cp s3://camelyon-dataset/CAMELYON16/images/normal_001.tif data/raw/normal_001.tif --no-sign-request --region us-west-2

aws s3 cp s3://camelyon-dataset/CAMELYON16/annotations/tumor_091.xml data/annotations/tumor_091.xml --no-sign-request --region us-west-2
```

Create the required local data and output directories before running the pipeline.

### Generate Preprocessing Results

```bash
python src/data/visualize.py
python src/data/tissue_mask.py
python src/data/tumor_mask.py
python src/data/patch_extraction.py
```

The generated patch manifest is stored at:

```text
data/manifests/patches.parquet
```

## 10. Repository Structure

```text
MetaSpot/
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── src/
│   └── data/
│       ├── annotations.py
│       ├── visualize.py
│       ├── tissue_mask.py
│       ├── tumor_mask.py
│       └── patch_extraction.py
└── docs/
    ├── figures/
    └── experiments/
        └── patch_statistics.csv
```

Raw datasets, generated masks, local Python environments, model checkpoints, and runtime logs are excluded from version control.

## 11. Project Progress

- [x] GPU development environment
- [x] Remote development infrastructure
- [x] Pilot dataset acquisition
- [x] Whole-slide image processing
- [x] Annotation parsing and visualization
- [x] Tissue mask generation
- [x] Tumor mask generation
- [x] Multi-resolution patch extraction
- [x] Parquet manifest generation
- [ ] Dataset expansion and independent data splitting
- [ ] Coarse-resolution ResNet18 model
- [ ] Fine-resolution ResNet18 model
- [ ] Suspicion-based region selection
- [ ] Exploration-based region selection
- [ ] Budget-aware evaluation
- [ ] Small-lesion sensitivity and FROC analysis
- [ ] Interactive visualization interface

## 12. Team Members

| Member | Responsibilities |
|---|---|
| Eric Cheng | Data acquisition, preprocessing, and development infrastructure |
| Saha Dev Shanmugam | Model development and experimental evaluation |
| Yibo Yu | System integration and interactive visualization |

## 13. Disclaimer

MetaSpot is an academic research project developed for educational and experimental purposes. It is not intended for clinical diagnosis or medical decision-making.