from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/evaluation/v2")
OUT = ROOT / "test_bootstrap"

N_BOOT = 10000
SEED = 42
B = 0.05

def main():
    if OUT.exists():
        raise FileExistsError(OUT)

    df = pd.read_csv(
        ROOT / "test_review_budget/per_component.csv"
    )

    config = pd.read_csv("configs/slide_splits_180.csv")

    tumor_slides = sorted(
        config.loc[
            config.split.eq("test")
            & config.slide_id.str.startswith("tumor_"),
            "slide_id"
        ]
    )

    assert len(tumor_slides) == 17

    df = df[
        np.isclose(df.B, B)
        & (
            (df.strategy.eq("exhaustive") & np.isclose(df.C, 1.0))
            | (
                df.strategy.isin(["greedy", "hybrid", "random"])
                & np.isclose(df.C, 0.50)
            )
        )
    ].copy()

    strategies = ["greedy", "hybrid", "random", "exhaustive"]

    wide = df.pivot(
        index=["slide_id", "component_id", "size_group"],
        columns="strategy",
        values="detected"
    ).reset_index()

    assert len(wide) == 278
    assert wide[strategies].notna().all().all()
    assert set(wide.slide_id) == set(tumor_slides)

    for strategy in strategies:
        assert wide[strategy].isin([True, False, 0, 1]).all()
        wide[strategy] = wide[strategy].astype(int)

    rng = np.random.default_rng(SEED)

    draws = rng.integers(
        0, len(tumor_slides),
        size=(N_BOOT, len(tumor_slides))
    )

    groups = {
        "small_all": ["small", "very_small"],
        "small": ["small"],
        "very_small": ["very_small"],
        "large": ["large"],
        "all": ["small", "very_small", "large"]
    }

    comparisons = [
        ("exhaustive_minus_greedy", "exhaustive", "greedy"),
        ("greedy_minus_random", "greedy", "random"),
        ("hybrid_minus_greedy", "hybrid", "greedy")
    ]

    recall_rows = []
    comparison_rows = []

    for name, sizes in groups.items():
        part = wide[wide.size_group.isin(sizes)].copy()

        counts = part.groupby("slide_id").size().reindex(
            tumor_slides, fill_value=0
        ).to_numpy()

        hits = part.groupby("slide_id")[strategies].sum().reindex(
            tumor_slides, fill_value=0
        ).to_numpy()

        boot_total = counts[draws].sum(axis=1)
        boot_hits = hits[draws].sum(axis=1)

        valid = boot_total > 0

        boot_recall = (
            boot_hits[valid] / boot_total[valid, None]
        )

        observed = hits.sum(axis=0) / counts.sum()

        for j, strategy in enumerate(strategies):
            low, high = np.percentile(
                boot_recall[:, j], [2.5, 97.5]
            )

            recall_rows.append({
                "size_group": name,
                "strategy": strategy,
                "total_components": int(counts.sum()),
                "detected_components": int(hits[:, j].sum()),
                "recall": observed[j],
                "ci95_low": low,
                "ci95_high": high,
                "valid_bootstraps": int(valid.sum())
            })

        for label, a, b in comparisons:
            ia = strategies.index(a)
            ib = strategies.index(b)

            delta = (
                boot_recall[:, ia] - boot_recall[:, ib]
            ) * 100

            low, high = np.percentile(delta, [2.5, 97.5])

            gained = int(
                (part[a].eq(1) & part[b].eq(0)).sum()
            )

            lost = int(
                (part[a].eq(0) & part[b].eq(1)).sum()
            )

            comparison_rows.append({
                "size_group": name,
                "comparison": label,
                "difference_pp": (observed[ia] - observed[ib]) * 100,
                "ci95_low_pp": low,
                "ci95_high_pp": high,
                "gained_components": gained,
                "lost_components": lost,
                "net_gain": gained - lost,
                "valid_bootstraps": int(valid.sum())
            })

    recalls = pd.DataFrame(recall_rows)
    comparisons_df = pd.DataFrame(comparison_rows)

    OUT.mkdir(parents=True, exist_ok=False)

    recalls.to_csv(OUT / "recall_confidence_intervals.csv", index=False)
    comparisons_df.to_csv(OUT / "paired_comparisons.csv", index=False)

    print("\n===== Primary Endpoint: Small Lesions =====")
    print(
        recalls[recalls.size_group.eq("small_all")]
        .round(4).to_string(index=False)
    )

    print("\n===== Paired Comparisons =====")
    print(
        comparisons_df[comparisons_df.size_group.eq("small_all")]
        .round(4).to_string(index=False)
    )

    primary = comparisons_df[
        comparisons_df.size_group.eq("small_all")
        & comparisons_df.comparison.eq("exhaustive_minus_greedy")
    ].iloc[0]

    print("\n===== Engineering Target =====")
    print(f"Observed recall gap: {primary.difference_pp:.2f} pp")
    print(
        f"95% CI: [{primary.ci95_low_pp:.2f}, "
        f"{primary.ci95_high_pp:.2f}] pp"
    )
    print("Point estimate meets target:", primary.difference_pp <= 5)
    print("Upper CI within target:", primary.ci95_high_pp <= 5)

    print("\nPASS: Bootstrap completed.")
    print("PASS: Saved", OUT)


if __name__ == "__main__":
    main()
