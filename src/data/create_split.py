"""Apply the fixed, version-controlled MetaSpot slide split to patch metadata."""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def create_split(manifest: Path, config: Path, output: Path) -> None:
    df = pd.read_parquet(manifest)
    splits = pd.read_csv(config, dtype=str)
    if set(splits.columns) != {"slide_id", "split"}:
        raise ValueError("Split configuration must contain slide_id and split")
    if splits.isna().any().any() or splits.slide_id.duplicated().any():
        raise ValueError("Missing or duplicate slide IDs in split configuration")
    expected = {"train": 20, "val": 4, "test": 6}
    if splits.split.value_counts().to_dict() != expected:
        raise ValueError(f"Expected slide counts: {expected}")
    if not {"slide_id", "patch_id", "scale", "label"}.issubset(df.columns):
        raise ValueError("Manifest lacks required columns")
    if df.slide_id.isna().any() or set(df.slide_id) != set(splits.slide_id):
        raise ValueError("Manifest and configuration have different slide IDs")
    if df.patch_id.isna().any() or not df.patch_id.is_unique:
        raise ValueError("Missing or duplicate patch IDs")
    if not df.label.isin([0, 1]).all() or set(df.scale) != {"coarse", "fine"}:
        raise ValueError("Invalid patch labels or scales")
    if "split" in df.columns:
        raise ValueError("Input manifest already contains a split column")
    df = df.assign(split=df.slide_id.map(splits.set_index("slide_id").split))
    if df.split.isna().any() or not df.groupby("slide_id").split.nunique().eq(1).all():
        raise ValueError("Invalid slide assignment")
    for split in expected:
        for scale in ("coarse", "fine"):
            if set(df.loc[(df.split == split) & (df.scale == scale), "label"]) != {0, 1}:
                raise ValueError(f"Both classes are required in {split}/{scale}")
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output, index=False)
    print("Slides per split:\n", df.groupby("split").slide_id.nunique())
    print("Patch counts:\n", df.groupby("split").size())
    print("Class distribution:\n", df.groupby(["split", "scale", "label"]).size().unstack(fill_value=0))
    print(f"PASS: {len(df)} patches, no slide overlap. Saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/patches_30slides.parquet")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/slide_splits.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/patches_30slides_split.parquet")
    args = parser.parse_args()
    if args.manifest.resolve() == args.output.resolve():
        parser.error("Input and output manifests must be different")
    create_split(args.manifest, args.config, args.output)


if __name__ == "__main__":
    main()
