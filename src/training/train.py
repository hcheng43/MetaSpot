"""MetaSpot patch classifier: train on train split, select by validation AP.

Run from the repository root with python -m src.training.train.
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet18, ResNet18_Weights

from src.data.wsi_dataset import WSIPatchDataset, MANIFEST


def make_model(pretrained):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    return model


def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, n = 0.0, 0
    labels_all, scores_all = [], []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels_gpu = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, labels_gpu)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite validation loss")
            total_loss += loss.item() * len(labels)
            n += len(labels)
            scores_all.extend(logits.float().softmax(dim=1)[:, 1].cpu().tolist())
            labels_all.extend(labels.tolist())
    if n == 0 or len(set(labels_all)) != 2:
        raise RuntimeError("Validation must contain both classes")
    return {
        "val_loss": total_loss / n,
        "val_ap": float(average_precision_score(labels_all, scores_all)),
        "val_roc_auc": float(roc_auc_score(labels_all, scores_all)),
    }


def train_epoch(model, loader, optimizer, scaler, criterion, device, epoch):
    model.train()
    total_loss, n = 0.0, 0
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(images)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(labels)
        n += len(labels)
        if step == 1 or step % 50 == 0 or step == len(loader):
            print(f"Epoch {epoch} | batch {step}/{len(loader)} | loss {total_loss/n:.4f}", flush=True)
    if n == 0:
        raise RuntimeError("No training batches")
    return total_loss / n


def smoke_validation_subset(dataset, batch_size):
    # Small class-balanced subset for connectivity checks only, not evaluation.
    indices = []
    for label in (0, 1):
        selected = torch.where(dataset.labels == label)[0][:batch_size].tolist()
        if not selected:
            raise RuntimeError(f"Missing validation class {label}")
        indices.extend(selected)
    return Subset(dataset, indices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", choices=["coarse", "fine"], default="coarse")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--pretrained", action="store_true", help="Use ImageNet weights (may download once)")
    p.add_argument("--smoke", action="store_true", help="Only two train batches and small validation; no checkpoints")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--samples-per-epoch", type=int, default=None)
    p.add_argument("--cpu-threads", type=int, default=None)
    p.add_argument("--val-workers", type=int, default=None)
    args = p.parse_args()

    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            p.error("cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(1)

    if args.val_workers is not None and args.val_workers < 0:
        p.error("val-workers must be nonnegative")

    print("CPU threads:", torch.get_num_threads(), flush=True)
    print("Interop threads:", torch.get_num_interop_threads(), flush=True)
    print("Training workers:", args.workers, flush=True)

    if args.samples_per_epoch is not None and args.samples_per_epoch < 1:
        p.error("samples-per-epoch must be positive")

    if not args.manifest.is_file():
        p.error(f"Manifest not found: {args.manifest}")

    if not args.smoke and args.manifest.resolve() != MANIFEST.resolve() and args.output is None:
        p.error("Custom manifest requires an explicit --output directory")

    print("Manifest:", args.manifest.resolve(), flush=True)
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.workers < 0:
        p.error("Invalid training configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    train_data = WSIPatchDataset(split="train", scale=args.scale, manifest=args.manifest)
    val_data = WSIPatchDataset(split="val", scale=args.scale, manifest=args.manifest)
    try:
        print("Scale:", args.scale)
        print("Train patches:", len(train_data), "classes:", torch.bincount(train_data.labels, minlength=2).tolist())
        print("Val patches:", len(val_data), "classes:", torch.bincount(val_data.labels, minlength=2).tolist())
        if args.smoke:
            print("SMOKE TEST ONLY: small balanced validation subset; no performance claims or checkpoints.")
        val_subset = smoke_validation_subset(val_data, args.batch_size) if args.smoke else val_data
        samples = (
            2 * args.batch_size if args.smoke
            else args.samples_per_epoch or len(train_data)
        )
        print("Training samples per epoch:", samples, flush=True)
        sampler = train_data.make_sampler(num_samples=samples)
        loader_args = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                           persistent_workers=args.workers > 0)
        train_loader = DataLoader(train_data, sampler=sampler, **loader_args)
        val_loader_args = dict(loader_args)

        if args.val_workers is not None:
            val_loader_args["num_workers"] = args.val_workers
            val_loader_args["persistent_workers"] = False

        val_loader = DataLoader(
            val_subset,
            shuffle=False,
            **val_loader_args
        )
        model = make_model(args.pretrained).to(device)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scaler = torch.amp.GradScaler("cuda")
        epochs = 1 if args.smoke else args.epochs
        out = args.output or Path("results/training") / f"{args.scale}_v1"
        if not args.smoke:
            out.mkdir(parents=True, exist_ok=False)
        best_ap = -1.0
        for epoch in range(1, epochs + 1):
            torch.cuda.reset_peak_memory_stats()
            train_loss = train_epoch(model, train_loader, optimizer, scaler, criterion, device, epoch)
            if args.smoke:
                metrics = evaluate(model, val_loader, device, criterion)
                print(f"Smoke train loss: {train_loss:.4f} | smoke val loss: {metrics['val_loss']:.4f}")
                print(f"Peak allocated GPU memory (GiB): {torch.cuda.max_memory_allocated()/2**30:.3f}")
                print("PASS: Real WSI training and validation smoke test")
                break
            metrics = evaluate(model, val_loader, device, criterion)
            row = dict(epoch=epoch, train_loss=train_loss, **metrics,
                       peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
            print("Epoch summary:", row, flush=True)
            with (out / "history.csv").open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if epoch == 1:
                    writer.writeheader()
                writer.writerow(row)
            if metrics["val_ap"] > best_ap:
                best_ap = metrics["val_ap"]
                # Store model weights and the metadata needed for inference.
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "architecture": "resnet18",
                    "manifest_name": args.manifest.name,
                    "train_samples_per_epoch": samples,
                    "train_patch_count": len(train_data),
                    "val_patch_count": len(val_data),
                    "scale": args.scale,
                    "epoch": epoch,
                    "metrics": metrics,
                    "pretrained": args.pretrained,
                    "class_names": ["negative", "positive"],
                    "image_size": 256,
                    "normalization_mean": [0.485, 0.456, 0.406],
                    "normalization_std": [0.229, 0.224, 0.225],
                }
                temporary = out / "best.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(out / "best.pt")
                print("Saved best validation AP checkpoint:", out / "best.pt", flush=True)
        if not args.smoke:
            print(f"Training completed. Best validation AP: {best_ap:.4f}")
    finally:
        train_data.close()
        val_data.close()


if __name__ == "__main__":
    main()
