from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.review_budget import load_mask, lesion_points

ROOT = Path("results/inference/v2")
OUT = Path("results/evaluation/v2/val_exploration_ablation")

BUDGETS = [0.10, 0.25, 0.50]
EXPLORATIONS = [0.0, 0.1, 0.2, 0.4, 1.0]
SEEDS = [42, 43, 44, 45, 46]
B = 0.05


def main():
    if OUT.exists():
        raise FileExistsError(OUT)

    fine = pd.read_parquet(
        "data/manifests/patches_180slides_split.parquet",
        filters=[("split", "==", "val"), ("scale", "==", "fine")]
    )

    scores = pd.read_parquet(ROOT / "val_fine.parquet")
    mapping = pd.read_parquet(ROOT / "val_region_mapping.parquet")
    reference = pd.read_csv(
        "data/manifests/lesion_components_180slides.csv"
    )

    fine = fine.merge(
        scores[["patch_id", "tumor_score"]],
        on="patch_id",
        validate="one_to_one"
    ).merge(
        mapping[["patch_id", "coarse_score", "has_coarse_parent"]],
        on="patch_id",
        validate="one_to_one"
    )

    assert len(fine) == len(scores) == len(mapping) == 133632

    slide_rows = []
    component_rows = []

    for slide_no, (sid, f) in enumerate(
        fine.groupby("slide_id", sort=True)
    ):
        f = f.sort_values("patch_id").reset_index(drop=True)
        n = len(f)

        tissue, tm = load_mask(sid, "tissue")
        tumor, um = load_mask(sid, "tumor")

        ds = float(tm["downsample"])
        tissue_pixels = int(tissue.sum())
        cap = int(B * tissue_pixels)

        assert tissue.shape == tumor.shape
        assert np.isclose(ds, float(um["downsample"]))
        assert tissue_pixels > 0

        ref, points = lesion_points(
            tumor, ds, reference[reference.slide_id.eq(sid)]
        )

        h, w = tissue.shape

        x = f.x.to_numpy(dtype=float)
        y = f.y.to_numpy(dtype=float)
        span = f.patch_size.to_numpy() * f.downsample.to_numpy()

        x0 = np.floor(x / ds).astype(int)
        y0 = np.floor(y / ds).astype(int)
        x1 = np.minimum(w, np.ceil((x+span)/ds).astype(int))
        y1 = np.minimum(h, np.ceil((y+span)/ds).astype(int))

        priority = np.where(
            f.has_coarse_parent.to_numpy(),
            f.coarse_score.to_numpy(dtype=float),
            -np.inf
        )

        fine_order = np.lexsort((
            f.patch_id.to_numpy(dtype=str),
            -f.tumor_score.to_numpy()
        ))

        labels = f.label.to_numpy()

        for seed in SEEDS:
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, slide_no])
            )

            random_order = rng.permutation(n)

            tie_rank = np.empty(n, dtype=int)
            tie_rank[random_order] = np.arange(n)

            guided_order = np.lexsort((tie_rank, -priority))

            for c in BUDGETS:
                k = min(n, max(1, int(np.floor(c*n + 1e-10))))

                for e in EXPLORATIONS:
                    explore_k = int(np.floor(e*k + 1e-10))
                    guided_k = k - explore_k

                    selected = np.zeros(n, dtype=bool)
                    selected[guided_order[:guided_k]] = True

                    remaining = random_order[~selected[random_order]]
                    selected[remaining[:explore_k]] = True

                    assert selected.sum() == k

                    ranked = fine_order[selected[fine_order]]

                    used = np.zeros_like(tissue, dtype=bool)
                    reviewed = 0
                    accepted = []

                    for idx in ranked:
                        region = np.s_[y0[idx]:y1[idx], x0[idx]:x1[idx]]

                        new_pixels = int(
                            (tissue[region] & ~used[region]).sum()
                        )

                        if reviewed + new_pixels > cap:
                            break

                        used[region] |= tissue[region]
                        reviewed += new_pixels
                        accepted.append(idx)

                    accepted = np.asarray(accepted, dtype=int)

                    detected = np.zeros(len(ref), dtype=bool)

                    if len(accepted) and len(ref):
                        detected = (
                            (points[:, 0][None, :] >= x[accepted, None])
                            & (points[:, 0][None, :] <
                               (x+span)[accepted, None])
                            & (points[:, 1][None, :] >= y[accepted, None])
                            & (points[:, 1][None, :] <
                               (y+span)[accepted, None])
                        ).any(axis=0)

                    strategy = (
                        "greedy" if e == 0
                        else "random" if e == 1
                        else "hybrid"
                    )

                    slide_rows.append({
                        "slide_id": sid,
                        "seed": seed,
                        "strategy": strategy,
                        "C": c,
                        "B": B,
                        "exploration": e,
                        "scanned_fine": k,
                        "actual_B": reviewed / tissue_pixels,
                        "review_windows": len(accepted),
                        "total_components": len(ref),
                        "detected_components": int(detected.sum()),
                        "false_windows": int(
                            (labels[accepted] == 0).sum()
                        )
                    })

                    part = ref[
                        ["slide_id", "component_id", "size_group"]
                    ].copy()

                    part["seed"] = seed
                    part["strategy"] = strategy
                    part["C"] = c
                    part["B"] = B
                    part["exploration"] = e
                    part["detected"] = detected

                    component_rows.append(part)

        print(
            f"[{slide_no+1}/20] {sid} | ablation completed",
            flush=True
        )

    slides = pd.DataFrame(slide_rows)
    components = pd.concat(component_rows, ignore_index=True)

    assert slides.actual_B.le(B + 1e-12).all()

    # Reproduce the previous seed-42 review evaluation.
    previous = pd.read_csv(
        "results/evaluation/v2/val_review_budget/per_component.csv"
    )

    previous = previous[
        previous.B.eq(B)
        & previous.C.isin(BUDGETS)
        & previous.strategy.isin(["greedy", "hybrid", "random"])
    ]

    current = components[
        components.seed.eq(42)
        & components.exploration.isin([0.0, 0.2, 1.0])
    ]

    check = current.merge(
        previous,
        on=["slide_id", "component_id", "strategy", "C", "B"],
        suffixes=("_new", "_old"),
        validate="one_to_one"
    )

    assert len(check) == len(previous) == len(current)
    assert check.detected_new.eq(check.detected_old).all()

    # Paired comparison against greedy using the same random seed.
    greedy = components[
        components.exploration.eq(0)
    ][
        ["slide_id", "component_id", "seed", "C", "detected"]
    ].rename(columns={"detected": "greedy_detected"})

    components = components.merge(
        greedy,
        on=["slide_id", "component_id", "seed", "C"],
        validate="many_to_one"
    )

    components["recovered"] = (
        components.detected & ~components.greedy_detected
    )

    components["lost"] = (
        ~components.detected & components.greedy_detected
    )

    small_all = components[
        components.size_group.isin(["small", "very_small"])
    ].copy()

    small_all["size_group"] = "small_all"

    analysis = pd.concat(
        [components, small_all],
        ignore_index=True
    )

    per_seed = analysis.groupby(
        ["seed", "C", "exploration", "size_group"],
        as_index=False
    ).agg(
        total_components=("component_id", "size"),
        detected_components=("detected", "sum"),
        recovered=("recovered", "sum"),
        lost=("lost", "sum")
    )

    per_seed["recall"] = (
        per_seed.detected_components / per_seed.total_components
    )

    per_seed["net_gain"] = per_seed.recovered - per_seed.lost

    summary = per_seed.groupby(
        ["C", "exploration", "size_group"],
        as_index=False
    ).agg(
        mean_recall=("recall", "mean"),
        std_recall=("recall", "std"),
        min_recall=("recall", "min"),
        max_recall=("recall", "max"),
        mean_recovered=("recovered", "mean"),
        mean_lost=("lost", "mean"),
        mean_net_gain=("net_gain", "mean")
    )

    OUT.mkdir(parents=True, exist_ok=False)

    slides.to_csv(OUT / "per_slide.csv", index=False)
    components.to_csv(OUT / "per_component.csv", index=False)
    per_seed.to_csv(OUT / "per_seed.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)

    print("\n===== Exploration Ablation: B = 5% =====")

    print(
        summary[summary.size_group.eq("small_all")]
        .sort_values(["C", "exploration"])
        .round(4).to_string(index=False)
    )

    print("\n===== Very Small Lesions: C = 50% =====")

    print(
        summary[
            summary.size_group.eq("very_small")
            & summary.C.eq(0.50)
        ].round(4).to_string(index=False)
    )

    print("\nPASS: Seed-42 results reproduced exactly.")
    print("PASS: All review budgets respected.")
    print("PASS: Saved", OUT)


if __name__ == "__main__":
    main()
