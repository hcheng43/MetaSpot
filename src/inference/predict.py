"""Patch-level inference for MetaSpot's trained ResNet18 classifiers.

Run from the repository root: python -m src.inference.predict --scale coarse
The default split is validation. Ground-truth labels are not exported or used
for inference. Scores are softmax outputs, not calibrated probabilities.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.data.wsi_dataset import WSIPatchDataset, MANIFEST
from src.training.train import make_model


ROOT = Path(__file__).resolve().parents[2]
METADATA = ["patch_id", "slide_id", "split", "scale", "level", "x", "y",
            "patch_size", "downsample", "actual_mpp"]


def load_model(scale, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != "resnet18" or checkpoint["scale"] != scale:
        raise ValueError("Checkpoint architecture or scale does not match the request")
    if checkpoint["class_names"] != ["negative", "positive"]:
        raise ValueError("Unexpected checkpoint class order")
    if checkpoint["image_size"] != 256:
        raise ValueError("Unexpected checkpoint image size")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["normalization_mean"],
                             checkpoint["normalization_std"]),
    ])
    model = make_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    print(f"Loaded {scale} checkpoint | best epoch: {checkpoint['epoch']}", flush=True)
    return model, transform


def score_patches(model, dataset, device, indices=None, batch_size=32, workers=0):
    """Score all patches or only selected positional indices, preserving order."""
    if indices is None:
        indices = list(range(len(dataset)))
    else:
        indices = [int(i) for i in indices]
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("Patch selection must be nonempty with unique indices")
    if min(indices) < 0 or max(indices) >= len(dataset):
        raise IndexError("Patch selection contains an invalid index")
    metadata = dataset.df.iloc[indices][METADATA].reset_index(drop=True).copy()
    if not metadata["patch_id"].is_unique:
        raise ValueError("Duplicate patch IDs")
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=False, num_workers=workers, pin_memory=True)
    chunks = []
    model.eval()
    with torch.inference_mode():
        for step, (images, _) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
            scores = logits.float().softmax(dim=1)[:, 1].cpu().numpy()
            if not np.isfinite(scores).all():
                raise RuntimeError("Non-finite model score")
            chunks.append(scores)
            if step == 1 or step % 50 == 0 or step == len(loader):
                print(f"Inference | batch {step}/{len(loader)}", flush=True)
    scores = np.concatenate(chunks)
    if len(scores) != len(metadata) or not ((scores >= 0) & (scores <= 1)).all():
        raise RuntimeError("Invalid score count or range")
    metadata["tumor_score"] = scores
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=["coarse", "fine"], required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Score at most 64 patches; do not save")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=None)
    args = parser.parse_args()

    if args.workers < 0:
        parser.error("workers must be nonnegative")

    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            parser.error("cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(1)

    if not args.manifest.is_file():
        parser.error("Manifest not found")

    if args.manifest.resolve() != MANIFEST.resolve():
        if args.checkpoint is None or args.output is None:
            parser.error("Custom manifest requires explicit checkpoint and output")

    print("Manifest:", args.manifest.resolve(), flush=True)
    print("Workers:", args.workers, flush=True)
    print("CPU threads:", torch.get_num_threads(), flush=True)
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if args.split == "test":
        print("WARNING: reserve the held-out test split until the inference strategy is fixed.")
    device = torch.device("cuda")
    checkpoint = args.checkpoint or ROOT / "results" / "training" / f"{args.scale}_v1" / "best.pt"
    output = args.output or ROOT / "results" / "inference" / f"{args.split}_{args.scale}.parquet"
    if not args.smoke and output.exists():
        raise FileExistsError(f"Output already exists: {output}. Use --output for another run.")
    model, transform = load_model(args.scale, checkpoint, device)
    dataset = WSIPatchDataset(split=args.split, scale=args.scale, transform=transform, manifest=args.manifest)
    try:
        indices = range(min(64, len(dataset))) if args.smoke else None
        print(f"GPU: {torch.cuda.get_device_name(0)} | split: {args.split} | scale: {args.scale}")
        results = score_patches(model, dataset, device, indices, args.batch_size, workers=args.workers)
        print(f"Scored patches: {len(results)}")
        print(f"Score range: {results.tumor_score.min():.6f} to {results.tumor_score.max():.6f}")
        if args.smoke:
            print("PASS: Inference smoke test (no file saved)")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(output.name + ".tmp")
            try:
                results.to_parquet(temporary, index=False)
                temporary.replace(output)
            finally:
                if temporary.exists():
                    temporary.unlink()
            print(f"PASS: Saved {len(results)} patch scores to {output}")
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
