import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.evaluation.lesion_evaluation import component_geometry

KEY = ["patch_id", "slide_id", "split", "scale"]
GEOMETRY = ["x", "y", "patch_size", "downsample", "actual_mpp"]
THRESHOLDS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    split = args.split
    folder = Path("results/inference/v2")
    out = Path(f"results/evaluation/v2/{split}_lesion_size_sweep")

    if out.exists():
        raise FileExistsError(out)

    fine = pd.read_parquet(
        "data/manifests/patches_180slides_split.parquet",
        columns=KEY + GEOMETRY + ["label"],
        filters=[("split", "==", split), ("scale", "==", "fine")]
    )

    scores = pd.read_parquet(folder / f"{split}_fine.parquet")

    fine = fine.merge(
        scores[KEY + ["tumor_score"]],
        on=KEY,
        validate="one_to_one"
    )

    assert len(fine) == len(scores)
    assert fine.patch_id.is_unique
    assert np.isfinite(fine.tumor_score).all()
    assert fine.tumor_score.between(0, 1).all()

    selections = pd.read_parquet(
        folder / f"{split}_selections.parquet",
        columns=KEY + ["strategy", "budget"]
    )

    assert not selections.duplicated(
        ["strategy", "budget", "patch_id"]
    ).any()

    reference = pd.read_csv(
        "data/manifests/lesion_components_180slides.csv"
    )

    budgets = sorted(selections.budget.unique())
    strategies = ["random", "greedy", "hybrid"]

    detail_rows = []
    slide_rows = []

    for i, (sid, f) in enumerate(fine.groupby("slide_id"), 1):
        f = f.reset_index(drop=True)

        mask = cv2.imread(
            f"data/processed/{sid}_tumor_mask.png", 0
        )

        meta = json.loads(
            Path(f"data/processed/{sid}_tumor_mask.json")
            .read_text(encoding="utf-8-sig")
        )

        components, hits, n = component_geometry(f, mask, meta)

        sizes = reference.loc[
            reference.slide_id.eq(sid),
            ["component_id", "area_pixels", "size_mm", "size_group"]
        ]

        components = components.merge(
            sizes,
            on="component_id",
            validate="one_to_one"
        )

        assert len(components) == n - 1 == len(sizes)
        assert components.mask_pixels.eq(components.area_pixels).all()

        probabilities = f.tumor_score.to_numpy()
        labels = f.label.to_numpy()

        patch_indices = np.repeat(
            np.arange(len(f)),
            [len(h) for h in hits]
        )

        component_ids = np.concatenate(hits).astype(int)

        slide_selections = selections[
            selections.slide_id.eq(sid)
        ]

        configs = [
            ("exhaustive", 1.0, np.ones(len(f), dtype=bool))
        ]

        for budget in budgets:
            expected = min(
                len(f),
                max(1, int(np.floor(budget * len(f) + 1e-10)))
            )

            for strategy in strategies:
                chosen = slide_selections[
                    slide_selections.strategy.eq(strategy)
                    & slide_selections.budget.eq(budget)
                ]

                selected = f.patch_id.isin(chosen.patch_id).to_numpy()

                assert selected.sum() == len(chosen) == expected

                configs.append((strategy, budget, selected))

        for strategy, budget, selected in configs:
            incidence = selected[patch_indices]

            best_scores = np.full(n, -1.0)

            np.maximum.at(
                best_scores,
                component_ids[incidence],
                probabilities[patch_indices[incidence]]
            )

            best_scores = best_scores[1:]

            for threshold in THRESHOLDS:
                detected = best_scores >= threshold
                flagged = selected & (probabilities >= threshold)

                part = components.assign(
                    slide_id=sid,
                    split=split,
                    strategy=strategy,
                    budget=budget,
                    threshold=threshold,
                    candidate_hit=components.available_patches.gt(0),
                    selected_hit=best_scores >= 0,
                    detected_hit=detected,
                    max_selected_score=best_scores
                )

                detail_rows.append(part)

                slide_rows.append({
                    "slide_id": sid,
                    "split": split,
                    "strategy": strategy,
                    "budget": budget,
                    "threshold": threshold,
                    "fine_scans": int(selected.sum()),
                    "total_components": n - 1,
                    "detected_components": int(detected.sum()),
                    "false_positive_patches": int(
                        (flagged & (labels == 0)).sum()
                    )
                })

        print(
            f"[{i}/{fine.slide_id.nunique()}] {sid} | "
            f"components={n-1} | "
            f"with candidates={components.available_patches.gt(0).sum()}",
            flush=True
        )

    detail = pd.concat(detail_rows, ignore_index=True)
    per_slide = pd.DataFrame(slide_rows)

    keys = ["split", "strategy", "budget", "threshold", "size_group"]

    summary = detail.groupby(keys, as_index=False).agg(
        total_components=("component_id", "size"),
        candidate_components=("candidate_hit", "sum"),
        selected_components=("selected_hit", "sum"),
        detected_components=("detected_hit", "sum")
    )

    summary["candidate_coverage"] = (
        summary.candidate_components / summary.total_components
    )

    summary["selection_recall"] = (
        summary.selected_components / summary.total_components
    )

    summary["detection_recall"] = (
        summary.detected_components / summary.total_components
    )

    exhaustive = summary[
        summary.strategy.eq("exhaustive")
    ][["threshold", "size_group", "detection_recall"]].rename(
        columns={"detection_recall": "exhaustive_recall"}
    )

    summary = summary.merge(
        exhaustive,
        on=["threshold", "size_group"],
        validate="many_to_one"
    )

    summary["recall_gap_pp"] = (
        summary.exhaustive_recall - summary.detection_recall
    ) * 100

    assert np.allclose(
        summary.loc[summary.budget.eq(1.0), "recall_gap_pp"], 0
    )

    out.mkdir(parents=True, exist_ok=False)

    detail.to_csv(out / "per_component.csv", index=False)
    per_slide.to_csv(out / "per_slide.csv", index=False)
    summary.to_csv(out / "size_metrics.csv", index=False)

    print("\n===== Candidate Coverage =====")

    print(
        summary[
            summary.strategy.eq("exhaustive")
            & summary.threshold.eq(0.05)
        ][
            ["size_group", "total_components",
             "candidate_components", "candidate_coverage"]
        ].round(4).to_string(index=False)
    )

    print("\n===== Small-Lesion Detection =====")

    view = summary[
        summary.size_group.isin(["very_small", "small"])
        & summary.threshold.isin([0.05, 0.5, 0.9])
        & (
            summary.strategy.eq("exhaustive")
            | (
                summary.strategy.isin(["greedy", "hybrid"])
                & summary.budget.isin([0.25, 0.5])
            )
        )
    ]

    columns = [
        "size_group", "strategy", "budget", "threshold",
        "total_components", "detected_components",
        "detection_recall", "recall_gap_pp"
    ]

    print(
        view[columns]
        .sort_values(["size_group", "threshold", "budget", "strategy"])
        .round(4).to_string(index=False)
    )

    print("\nPASS: All 100% budgets reproduce exhaustive detection.")
    print("PASS: Saved", out)


if __name__ == "__main__":
    main()
