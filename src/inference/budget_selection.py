"""Label-free per-slide fine-patch budget selection for MetaSpot.

Compare uniform random, coarse-guided greedy, and guided + exploration at
identical fine-patch budgets. This module does not read fine scores or labels.
Run from the repo root: python -m src.inference.budget_selection
"""
import argparse
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ["patch_id", "slide_id", "split", "scale", "coarse_patch_id",
           "coarse_score", "has_coarse_parent"]
DEFAULT_BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]


def select_patches(mapping, budgets=DEFAULT_BUDGETS, exploration=0.2, seed=42):
    """Return selected IDs for each strategy/budget/slide, no fine scores."""
    budgets = sorted(set(float(x) for x in budgets))
    if not budgets or any(not np.isfinite(x) or not 0 < x <= 1 for x in budgets):
        raise ValueError("Budgets must be finite fractions in (0, 1]")
    if not np.isfinite(exploration) or not 0 <= exploration <= 1:
        raise ValueError("Exploration must be in [0, 1]")
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    df = mapping[COLUMNS].copy()
    if df.empty or df[["patch_id", "slide_id", "split", "scale", "has_coarse_parent"]].isna().any().any():
        raise ValueError("Missing mapping data")
    if not df.patch_id.is_unique or not df.scale.eq("fine").all() or df.split.nunique() != 1:
        raise ValueError("Expected unique fine-patch IDs from one split")
    if not pd.api.types.is_bool_dtype(df.has_coarse_parent):
        raise ValueError("has_coarse_parent must be boolean")
    parent = df.has_coarse_parent.to_numpy(dtype=bool)
    scores = df.coarse_score.to_numpy(dtype=float, na_value=np.nan)
    if not np.array_equal(parent, df.coarse_patch_id.notna().to_numpy()):
        raise ValueError("Inconsistent parent IDs")
    if not np.isfinite(scores[parent]).all() or ((scores[parent] < 0) | (scores[parent] > 1)).any() or not np.isnan(scores[~parent]).all():
        raise ValueError("Invalid parent scores")
    parts = []
    for slide_no, (_, group) in enumerate(df.groupby("slide_id", sort=True)):
        g = group.sort_values("patch_id").reset_index(drop=True)
        n = len(g)
        has_parent = g.has_coarse_parent.to_numpy(dtype=bool)
        score = g.coarse_score.to_numpy(dtype=float, na_value=np.nan)
        # A stable per-slide seed gives reproducible tie-breaking and exploration.
        rng = np.random.default_rng(np.random.SeedSequence([seed, slide_no]))
        random_order = rng.permutation(n)
        tie_rank = np.empty(n, dtype=int)
        tie_rank[random_order] = np.arange(n)
        # Missing parent ranks after every mapped patch; no artificial score is
        # stored. Equal coarse scores are resolved by the seeded tie priority.
        priority = np.where(has_parent, score, -np.inf)
        guided_order = np.lexsort((tie_rank, -priority))
        for budget in budgets:
            # A nonzero budget selects at least one patch on each nonempty slide.
            # The epsilon avoids integer-boundary floating point artifacts.
            k = min(n, max(1, int(np.floor(budget * n + 1e-10))))
            explore_k = min(k, int(np.floor(exploration * k + 1e-10)))
            guided_k = k - explore_k
            chosen_guided = guided_order[:guided_k]
            used = np.zeros(n, dtype=bool)
            used[chosen_guided] = True
            # Uniform exploration from all unselected patches, including orphans.
            chosen_explore = random_order[~used[random_order]][:explore_k]
            hybrid = np.concatenate([chosen_guided, chosen_explore])
            greedy = guided_order[:k]
            variants = {
                "random": (random_order[:k], np.repeat("random", k)),
                "greedy": (greedy, np.where(has_parent[greedy], "guided", "fallback")),
                "hybrid": (hybrid, np.concatenate([
                    np.where(has_parent[chosen_guided], "guided", "fallback"),
                    np.repeat("exploration", explore_k)])),
            }
            for strategy, (indices, reasons) in variants.items():
                if len(indices) != k or len(np.unique(indices)) != k:
                    raise RuntimeError("Budget violation or duplicate selection")
                selected = g.iloc[indices].copy()
                selected["strategy"] = strategy
                selected["budget"] = budget
                selected["selection_reason"] = reasons
                selected["selection_rank"] = np.arange(1, k + 1)
                selected["slide_fine_patches"] = n
                selected["slide_budget_count"] = k
                selected["seed"] = seed
                selected["exploration_fraction"] = exploration
                parts.append(selected)
    result = pd.concat(parts, ignore_index=True)
    if result.duplicated(["strategy", "budget", "patch_id"]).any():
        raise RuntimeError("Duplicate selections")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--mapping", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--budgets", type=float, nargs="+", default=DEFAULT_BUDGETS)
    p.add_argument("--exploration", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.split == "test":
        print("WARNING: only use the held-out split after fixing the strategy.")
    folder = ROOT / "results/inference"
    mapping_path = args.mapping or folder / f"{args.split}_region_mapping.parquet"
    out = args.output or folder / f"{args.split}_budget_selection.parquet"
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose another --output")
    mapping = pd.read_parquet(mapping_path, columns=COLUMNS)
    if not mapping.split.eq(args.split).all():
        raise ValueError("Mapping split does not match request")
    result = select_patches(mapping, args.budgets, args.exploration, args.seed)
    summary = result.assign(unmapped=~result.has_coarse_parent,
                            exploration=result.selection_reason.eq("exploration"))
    summary = summary.groupby(["budget", "strategy"]).agg(
        selected=("patch_id", "size"), unmapped=("unmapped", "sum"),
        exploration=("exploration", "sum"))
    summary["actual_fraction"] = summary.selected / len(mapping)
    print(f"Fine patch candidates: {len(mapping)} | slides: {mapping.slide_id.nunique()}")
    print(f"Seed: {args.seed} | hybrid exploration fraction: {args.exploration:.0%}")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{uuid4().hex}.tmp.parquet")
    try:
        result.to_parquet(tmp, index=False)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"PASS: Saved {len(result)} selection records to {out}")


if __name__ == "__main__":
    main()
