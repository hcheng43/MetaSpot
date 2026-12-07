# MetaSpot V2

**AI-Guided Coarse-to-Fine Detection of Breast Cancer Metastases in Whole-Slide Images**

Columbia University | EECS E6893 - Big Data Analytics

## Project Overview

MetaSpot investigates whether AI-guided selective analysis can locate small breast cancer metastases under limited computational and tissue-review budgets.

The system combines multi-resolution WSI processing, coarse screening, spatial mapping, budget-aware selection, fine-resolution classification, and an interactive web application connected to trained GPU models.

V2 extends the original 30-slide pilot to 180 whole-slide images and introduces separate computational and tissue-review budgets.

The original pilot is documented in [README_v1.md](README_v1.md).

## Key Results

On 34 internal held-out test slides, the frozen Greedy strategy achieved the same aggregate small-lesion recall as exhaustive fine scanning while reducing computational workload and measured inference runtime.

| Metric | Greedy | Exhaustive |
|---|---:|---:|
| Fine-patch compute budget | 50% | 100% |
| Tissue-review budget | 5% | 5% |
| Small components detected | 143/264 | 143/264 |
| Small-lesion recall | 54.17% | 54.17% |
| Fine patches scored | 115,845 | 231,708 |
| Coarse patches scored | 16,105 | 0 |
| Total model patch evaluations | 131,950 | 231,708 |
| Mean live runtime | 120.95 s | 174.92 s |
| Runtime speedup | 1.446x | 1.00x |
| Runtime reduction | 30.85% | 0% |

Greedy reduces fine-patch scoring by approximately 50% and total model patch evaluations by 43.05%.

The paired slide-level bootstrap recall gap (Exhaustive minus Greedy) is 0.00 percentage points, with a 95% percentile confidence interval of [-1.53, 0.80] percentage points.

These results meet the provisional five-percentage-point engineering target. They do not establish clinical equivalence or formal clinical noninferiority.

## Dataset

The project uses labeled whole-slide images from the CAMELYON16 training cohort.

- 180 WSIs: 90 normal and 90 tumor slides.
- 1,332,266 multi-resolution patch records.
- Approximately 282 GiB of raw WSI storage.
- Dynamic OpenSlide region reading instead of individual exported patch images.

| Split | Normal | Tumor | WSIs | Coarse patches | Fine patches |
|---|---:|---:|---:|---:|---:|
| Training | 60 | 60 | 120 | 58,398 | 836,995 |
| Validation | 10 | 10 | 20 | 9,244 | 133,632 |
| Held-out test | 17 | 17 | 34 | 16,105 | 231,708 |
| Legacy test | 3 | 3 | 6 | 2,955 | 43,229 |
| Total | 90 | 90 | 180 | 86,702 | 1,245,564 |

The six previously evaluated V1 test slides are excluded from V2 training, validation, and formal test evaluation.

The official CAMELYON16 challenge test set is not used. Patient-level independence has not been verified.

## System Architecture

    CAMELYON16 Whole-Slide Images
                  |
        Tissue Mask & Patch Manifest
                  |
        Coarse ResNet18 Screening
                  |
        Spatial Mapping
                  |
        Budget-Aware Fine Selection (C)
                  |
        Fine ResNet18 Inference
                  |
        Score-Ranked Review Windows (B)
                  |
        Web Reviewer & Evaluation

Ground-truth annotations are used for supervised training and retrospective evaluation, not for inference-time selection or ranking.

## Model Training

Both classifiers use ImageNet-initialized ResNet18 models, weighted random sampling, AdamW optimization, and mixed-precision GPU training.

| Configuration | Coarse model | Fine model |
|---|---:|---:|
| Target resolution | 2.0 um/pixel | 0.5 um/pixel |
| Patch size | 256 x 256 | 256 x 256 |
| Epochs | 4 | 3 |
| Best epoch | 1 | 3 |
| Samples per epoch | 58,398 | 160,000 |
| Learning rate | 0.0001 | 0.00005 |
| Validation AP | 0.6171 | 0.7957 |
| Batch size | 32 | 32 |

Fine-model training uses weighted sampling with replacement rather than processing every training candidate in every epoch.

## Experimental Design

Two independent budgets are defined:

- C: fraction of fine-patch candidates scored by the fine model.
- B: maximum fraction of masked tissue area displayed for review, measured using the union of review-window tissue footprints.

Four strategies are compared:

- Random: uniform fine-patch selection.
- Greedy: selection prioritized by coarse-model scores.
- Hybrid: guided selection with 20% exploration.
- Exhaustive: all tissue-filtered fine candidates are scored.

The primary configuration was frozen before held-out test inference:

- Primary strategy: Greedy.
- C = 0.50.
- B = 0.05.
- Seed = 42.
- Hybrid exploration fraction = 0.20.
- Secondary patch-level threshold = 0.95.
- Primary review ranking has no fixed score threshold.

Small-lesion recall combines raster components in the below-0.2 mm and 0.2-to-2 mm size groups. A component is detected when its representative point falls within a displayed review window.

See [the frozen configuration](configs/experiment_v2_frozen.json).

## Held-out Test Results

### Primary endpoint at B = 5%

| Strategy | C | Detected small components | Recall |
|---|---:|---:|---:|
| Random | 50% | 95/264 | 35.98% |
| Hybrid | 50% | 142/264 | 53.79% |
| Greedy | 50% | 143/264 | 54.17% |
| Exhaustive | 100% | 143/264 | 54.17% |

Greedy improves recall over Random by 18.18 percentage points. The corresponding paired bootstrap interval is [0.00, 37.16] percentage points, reflecting uncertainty across the tumor slides.

Hybrid exploration recovered some components in validation experiments but did not consistently improve net recall over Greedy.

![Compute budget and recall](docs/experiments/v2/evaluation/figures/01_compute_budget_recall.png)

![Lesion-size comparison](docs/experiments/v2/evaluation/figures/03_lesion_size_comparison.png)

![Paired bootstrap comparisons](docs/experiments/v2/evaluation/figures/05_paired_recall_differences.png)

### Live inference benchmark

Three timed repetitions per strategy were performed on an NVIDIA RTX 4080, with rotated execution order.

| Strategy | Mean runtime | Sample SD | Speedup |
|---|---:|---:|---:|
| Exhaustive | 174.92 s | 4.51 s | 1.000x |
| Greedy | 120.95 s | 3.26 s | 1.446x |
| Hybrid | 122.25 s | 4.06 s | 1.431x |

All nine runs reproduced the expected selected patch IDs, threshold decisions, and primary review prefixes from retrospective evaluation.

![Live inference runtime](docs/experiments/v2/evaluation/figures/06_live_runtime.png)

![Computational workload](docs/experiments/v2/evaluation/figures/07_compute_workload.png)

Timing includes model setup, WSI reads, inference, and spatial selection. It excludes initial preprocessing, review ranking, evaluation, and export.

Peak allocated GPU memory was approximately 0.226 GiB across all three strategies. The results demonstrate runtime and patch-count savings, not GPU memory savings.

## Interactive Web Application

MetaSpot V2.1 provides a web-based WSI reviewer with:

- A library of all 180 slides, with dataset filters and search.
- Saved-result and live GPU inference modes.
- Separate computational and tissue-review budget controls.
- Native-resolution WSI patch viewing.
- Ranked review queues and reference annotations.
- Actual experimental results and visualizations.

The Experiments page remains restricted to the frozen 34-slide held-out evaluation.

Live inference has been smoke-tested on all four dataset splits. An additional tumor-slide test reproduced its saved review queue and returned native-resolution patch images and reference annotations successfully.

### Launch on the GPU host

From the repository root:

    .\.venv\Scripts\Activate.ps1
    python app/server.py --root . --check
    python app/server.py --root . --port 4173

Open http://localhost:4173 in a browser.

For remote access, use authorized SSH port forwarding rather than exposing the server publicly.

See [app/README.md](app/README.md) for application details.

## Environment

- Windows 11
- Python 3.12
- NVIDIA GeForce RTX 4080, 16 GB VRAM
- PyTorch with CUDA
- OpenSlide, OpenCV, Pandas, PyArrow, NumPy
- Matplotlib, psutil
- HTML, CSS, JavaScript, and Python HTTP backend

Dependencies are listed in requirements.txt. Exact experiment package versions are recorded in the archived environment metadata.

## Reproducing the Evaluation

The shared GPU host contains the required raw WSIs, masks, patch manifests, model checkpoints, and saved inference outputs.

Important local artifacts:

    data/manifests/patches_180slides_split.parquet
    configs/slide_splits_180.csv
    configs/experiment_v2_frozen.json
    results/training/coarse_v2_optimized/best.pt
    results/training/fine_v2_optimized/best.pt
    results/inference/v2/
    results/evaluation/v2/

The primary evaluation and analysis scripts are:

    python -m src.evaluation.review_budget --split test
    python -m src.evaluation.paired_bootstrap
    python -m src.evaluation.summarize_live_benchmark
    python -m src.evaluation.plot_v2_results
    python -m src.evaluation.archive_v2

These commands require the corresponding upstream local artifacts. Some scripts protect existing output directories and should only be rerun with appropriate output management.

The frozen configuration records SHA-256 hashes of the original model, manifest, split, and inference/evaluation files.

The compact repository archive does not contain the large WSI files, trained weights, or prediction Parquet files. Full reconstruction on a new machine requires acquiring these artifacts or regenerating them with the corresponding preprocessing and training code.

## Experiment Archive

The compact V2 archive is available at [docs/experiments/v2](docs/experiments/v2/).

It contains:

- Dataset metadata and split configuration.
- Training histories.
- Validation studies and held-out evaluation.
- Lesion-size and tissue-budget analysis.
- Exploration ablation results.
- Bootstrap confidence intervals.
- Nine live benchmark run summaries.
- Live-versus-cached consistency checks.
- Seven figures in PNG and SVG formats.
- Web application integration tests.
- Environment information and archive checksums.

## Team

| Member | Project responsibilities |
|---|---|
| Eric Cheng | Data acquisition, preprocessing, and development infrastructure |
| Saha Dev Shanmugam | Model development and experimental evaluation |
| Yibo Yu | System integration and interactive visualization |

## Limitations

The cohort is a selected subset of labeled CAMELYON16 data. Expansion favored smaller files due to local storage constraints, which may introduce selection bias.

Patient-level independence has not been verified. Lesions are image-derived raster components rather than clinically adjudicated deposits. The absolute recall confidence intervals remain wide, and false-positive review-window counts are not official CAMELYON16 FROC metrics.

Inference operates on tissue-filtered candidate patches from existing digitized WSIs. Runtime savings do not establish equivalent physical scanner acquisition savings.

MetaSpot is an academic research prototype, not a clinical diagnostic system.
