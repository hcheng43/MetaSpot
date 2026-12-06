"""Map fine-patch centers to coarse grid cells using level-0 coordinates.

The mapping uses only patch geometry and coarse model scores. Fine model
scores and ground-truth labels are deliberately excluded. Fine patches whose
coarse cell is absent (tissue filtering or slide edges) remain available for
exploration rather than being discarded.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = ["patch_id", "slide_id", "split", "scale", "level", "x", "y",
            "patch_size", "downsample", "actual_mpp"]


def validate_geometry(frame, scale):
    if frame.empty or frame[GEOMETRY].isna().any().any():
        raise ValueError(f"Empty or incomplete {scale} geometry")
    if not frame.patch_id.is_unique or not frame.scale.eq(scale).all():
        raise ValueError(f"Invalid IDs or scale in {scale} geometry")
    numeric = frame[["x", "y", "patch_size", "downsample"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric[:, :2] < 0).any() or (numeric[:, 2:] <= 0).any():
        raise ValueError(f"Invalid {scale} coordinates or patch sizes")


def map_regions(coarse, fine):
    """Return one row per fine patch; parent IDs/scores are null if unmapped."""
    validate_geometry(coarse, "coarse")
    validate_geometry(fine, "fine")
    if coarse.split.nunique() != 1 or fine.split.nunique() != 1 or coarse.split.iloc[0] != fine.split.iloc[0]:
        raise ValueError("Coarse and fine inputs must use the same single split")
    scores = coarse.tumor_score.to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid coarse scores")
    parents = {slide: group for slide, group in coarse.groupby("slide_id", sort=False)}
    parts = []
    for slide, children in fine.groupby("slide_id", sort=False):
        f = children[GEOMETRY].copy()
        c = parents.get(slide)
        if c is None:
            f["coarse_patch_id"] = pd.NA
            f["coarse_score"] = np.nan
        else:
            spans = c.patch_size.to_numpy(dtype=float) * c.downsample.to_numpy(dtype=float)
            span = spans[0]
            if not np.allclose(spans, span, rtol=0, atol=1e-8):
                raise ValueError(f"Nonuniform coarse grid on {slide}")
            # patch_extraction.py places origins at round(grid_index * span).
            # Recover those indices, then use nominal half-open grid cells.
            xy = c[["x", "y"]].to_numpy(dtype=float)
            grid = np.rint(xy / span).astype(np.int64)
            if not np.allclose(xy, grid * span, rtol=0, atol=0.500001):
                raise ValueError(f"Coarse origins do not match extraction grid on {slide}")
            cgrid = pd.DataFrame({"gx": grid[:, 0], "gy": grid[:, 1],
                                  "coarse_patch_id": c.patch_id.to_numpy(),
                                  "coarse_score": c.tumor_score.to_numpy()})
            if cgrid.duplicated(["gx", "gy"]).any():
                raise ValueError(f"Duplicate coarse grid cell on {slide}")
            fine_spans = f.patch_size.to_numpy(dtype=float) * f.downsample.to_numpy(dtype=float)
            if (fine_spans > span + 1e-8).any():
                raise ValueError(f"Fine patch is larger than coarse patch on {slide}")
            centers = f[["x", "y"]].to_numpy(dtype=float) + fine_spans[:, None] / 2
            cells = np.floor(centers / span).astype(np.int64)
            f["gx"], f["gy"] = cells[:, 0], cells[:, 1]
            f = f.merge(cgrid, on=["gx", "gy"], how="left", validate="many_to_one", sort=False)
            f = f.drop(columns=["gx", "gy"])
        parts.append(f)
    result = pd.concat(parts, ignore_index=True)
    if len(result) != len(fine) or not result.patch_id.is_unique or set(result.patch_id) != set(fine.patch_id):
        raise RuntimeError("Fine patch coverage changed during mapping")
    result["coarse_patch_id"] = result.coarse_patch_id.astype("string")
    result["coarse_score"] = pd.to_numeric(result.coarse_score, errors="raise")
    result["has_coarse_parent"] = result.coarse_patch_id.notna()
    if not result.has_coarse_parent.eq(result.coarse_score.notna()).all():
        raise RuntimeError("Missing or inconsistent parent scores")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/patches_30slides_split.parquet")
    p.add_argument("--coarse-scores", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    score_path = args.coarse_scores or ROOT / "results/inference" / f"{args.split}_coarse.parquet"
    out = args.output or ROOT / "results/inference" / f"{args.split}_region_mapping.parquet"
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose another --output")
    if not score_path.is_file():
        raise FileNotFoundError(f"Missing coarse predictions: {score_path}")
    if args.split == "test":
        print("WARNING: use the held-out test split only after fixing the inference strategy.")
    df = pd.read_parquet(args.manifest, columns=GEOMETRY)
    df = df[df.split.eq(args.split)]
    coarse = df[df.scale.eq("coarse")].copy()
    fine = df[df.scale.eq("fine")].copy()
    predictions = pd.read_parquet(score_path, columns=GEOMETRY + ["tumor_score"])
    validate_geometry(coarse, "coarse")
    validate_geometry(predictions, "coarse")
    # Verify the entire prediction metadata, not just matching counts.
    a = coarse[GEOMETRY].sort_values("patch_id").reset_index(drop=True)
    b = predictions[GEOMETRY].sort_values("patch_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-10)
    coarse = coarse.merge(predictions[["patch_id", "tumor_score"]], on="patch_id", validate="one_to_one")
    mapped = map_regions(coarse, fine)
    summary = mapped.groupby("slide_id").has_coarse_parent.agg(total="size", mapped="sum")
    summary["unmapped"] = summary.total - summary.mapped
    print(summary.to_string())
    print(f"Coarse patches: {len(coarse)}")
    print(f"Fine patches: {len(mapped)}")
    print(f"Mapped: {int(mapped.has_coarse_parent.sum())}")
    print(f"Unmapped (retained): {int((~mapped.has_coarse_parent).sum())}")
    print(f"Mapping coverage: {mapped.has_coarse_parent.mean():.2%}")
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + ".tmp")
    try:
        mapped.to_parquet(temp, index=False)
        temp.replace(out)
    finally:
        temp.unlink(missing_ok=True)
    print(f"PASS: Saved {len(mapped)} fine-patch mapping records to {out}")


if __name__ == "__main__":
    main()
