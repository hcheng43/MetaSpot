from pathlib import Path
import shutil
import hashlib
import json
import platform
import importlib.metadata
import torch

OUT = Path("docs/experiments/v2")
inventory = []

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

# Verify frozen experiment
config = json.loads(
    Path("configs/experiment_v2_frozen.json").read_text(
        encoding="utf-8-sig"
    )
)

for name, expected in config["sha256"].items():
    path = Path(name)
    assert path.is_file(), f"Missing: {path}"
    assert sha256(path) == expected, f"Modified: {path}"

print("PASS: Frozen experiment integrity verified.")

def archive(source, destination):
    source = Path(source)
    target = OUT / destination

    assert source.is_file(), f"Missing: {source}"

    if source.stat().st_size > 50 * 1024**2:
        raise ValueError(f"File too large: {source}")

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

    inventory.append({
        "source": source.as_posix(),
        "archive": target.relative_to(OUT).as_posix(),
        "bytes": target.stat().st_size,
        "sha256": sha256(target)
    })

def archive_folder(source, destination):
    source = Path(source)

    assert source.is_dir(), f"Missing directory: {source}"

    allowed = {".csv", ".json", ".png", ".svg", ".md"}

    files = [
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in allowed
    ]

    assert files, f"No archive files found: {source}"

    for path in files:
        archive(
            path,
            Path(destination) / path.relative_to(source)
        )

    print(f"PASS: Archived {source} ({len(files)} files)")

# Experiment configuration
for name in [
    "experiment_v2_frozen.json",
    "slide_splits_180.csv"
]:
    archive(f"configs/{name}", f"configs/{name}")

# Dataset metadata
for name in [
    "expansion_180slides_download.csv",
    "mask_quality_180slides.csv",
    "lesion_components_180slides.csv"
]:
    archive(
        f"data/manifests/{name}",
        f"data_manifests/{name}"
    )

# Training records
for scale in ["coarse", "fine"]:
    archive_folder(
        f"results/training/{scale}_v2_optimized",
        f"training/{scale}"
    )

# Evaluation results and figures
for name in [
    "val_threshold_005",
    "test_threshold_095",
    "val_lesion_size_sweep",
    "test_lesion_size_sweep",
    "val_review_budget",
    "test_review_budget",
    "val_exploration_ablation",
    "test_bootstrap",
    "test_live_benchmark",
    "figures"
]:
    archive_folder(
        f"results/evaluation/v2/{name}",
        f"evaluation/{name}"
    )

archive(
    "results/evaluation/v2/val_threshold_sweep.csv",
    "evaluation/val_threshold_sweep.csv"
)

# Nine live benchmark runs
for strategy in ["exhaustive", "greedy", "hybrid"]:
    for run in [1, 2, 3]:
        name = f"{strategy}_run{run}"

        archive_folder(
            f"results/pipeline/v2/test_benchmark/{name}",
            f"pipeline/{name}"
        )

# Web application validation
archive_folder(
    "results/app_validation",
    "app_validation"
)

# Environment metadata
packages = {}

for name in [
    "torch", "torchvision", "numpy", "pandas",
    "pyarrow", "openslide-python", "openslide-bin",
    "opencv-python", "scikit-learn",
    "matplotlib", "psutil", "Pillow"
]:
    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        pass

environment = {
    "platform": platform.platform(),
    "python": platform.python_version(),
    "gpu": torch.cuda.get_device_name(0),
    "cuda": torch.version.cuda,
    "packages": packages
}

(OUT / "environment.json").write_text(
    json.dumps(environment, indent=2),
    encoding="utf-8"
)

(OUT / "archive_inventory.json").write_text(
    json.dumps(inventory, indent=2),
    encoding="utf-8"
)

print("\n===== V2 Archive Summary =====")
print("Archived files:", len(inventory))
print("Archive size (MiB):", round(
    sum(x["bytes"] for x in inventory) / 2**20, 2
))
print("Location:", OUT.resolve())
print("PASS: V2 experiment archive completed.")
