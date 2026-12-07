import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KEY = ["patch_id", "slide_id", "split", "scale"]
C_BUDGETS = [0.05, 0.10, 0.20, 0.25, 0.30, 0.50]
B_BUDGETS = [0.01, 0.05, 0.10]
STRATEGIES = ["random", "greedy", "hybrid"]


def load_mask(sid, kind):
    root = Path("data/processed")
    mask = cv2.imread(str(root / f"{sid}_{kind}_mask.png"), 0)
    meta = json.loads(
        (root / f"{sid}_{kind}_mask.json")
        .read_text(encoding="utf-8-sig")
    )
    assert mask is not None
    assert meta["slide_id"] == sid
    return mask > 0, meta


def lesion_points(mask, ds, ref):
    n, cc, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )

    ref = ref.sort_values("component_id").reset_index(drop=True)

    assert len(ref) == n - 1
    np.testing.assert_array_equal(
        ref.component_id.to_numpy(), np.arange(1, n)
    )
    np.testing.assert_array_equal(
        ref.area_pixels.to_numpy(), stats[1:, cv2.CC_STAT_AREA]
    )

    points = []

    for k in range(1, n):
        x, y, w, h, area = stats[k]
        yy, xx = np.where(cc[y:y+h, x:x+w] == k)
        xx, yy = xx + x, yy + y
        cx, cy = centers[k]

        nearest = np.argmin((xx-cx)**2 + (yy-cy)**2)

        points.append([
            (xx[nearest] + 0.5) * ds,
            (yy[nearest] + 0.5) * ds
        ])

    return ref, np.asarray(points).reshape(-1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    split = args.split
    folder = Path("results/inference/v2")
    out = Path(f"results/evaluation/v2/{split}_review_budget")

    if out.exists():
        raise FileExistsError(out)

    fine = pd.read_parquet(
        "data/manifests/patches_180slides_split.parquet",
        columns=KEY + ["x", "y", "patch_size", "downsample", "label"],
        filters=[("split", "==", split), ("scale", "==", "fine")]
    )

    scores = pd.read_parquet(
        folder / f"{split}_fine.parquet",
        columns=KEY + ["tumor_score"]
    )

    total = len(fine)
    fine = fine.merge(scores, on=KEY, validate="one_to_one")

    assert len(fine) == len(scores) == total
    assert fine.patch_id.is_unique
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

    slide_rows = []
    component_rows = []
    window_rows = []

    for i, (sid, f) in enumerate(fine.groupby("slide_id"), 1):
        f = f.reset_index(drop=True)

        tissue, tm = load_mask(sid, "tissue")
        tumor, um = load_mask(sid, "tumor")

        ds = float(tm["downsample"])

        assert tissue.shape == tumor.shape
        assert np.isclose(ds, float(um["downsample"]))
        assert tm["origin_level0"] == [0, 0]
        assert tissue.sum() == tm["tissue_pixels"]
        assert tumor.sum() == um["tumor_pixels"]

        tissue_pixels = int(tissue.sum())
        assert tissue_pixels > 0

        h, w = tissue.shape

        ref, points = lesion_points(
            tumor, ds, reference[reference.slide_id.eq(sid)]
        )

        x = f.x.to_numpy(dtype=float)
        y = f.y.to_numpy(dtype=float)
        span = f.patch_size.to_numpy() * f.downsample.to_numpy()

        x0 = np.floor(x / ds).astype(int)
        y0 = np.floor(y / ds).astype(int)
        x1 = np.minimum(w, np.ceil((x + span) / ds).astype(int))
        y1 = np.minimum(h, np.ceil((y + span) / ds).astype(int))

        assert (x1 > x0).all()
        assert (y1 > y0).all()

        slide_sel = selections[selections.slide_id.eq(sid)]

        configs = [
            ("exhaustive", 1.0, np.ones(len(f), dtype=bool))
        ]

        for c in C_BUDGETS:
            for strategy in STRATEGIES:
                chosen = slide_sel[
                    slide_sel.strategy.eq(strategy)
                    & np.isclose(slide_sel.budget, c)
                ]

                selected = f.patch_id.isin(chosen.patch_id).to_numpy()
                expected = min(len(f), max(1, int(np.floor(c * len(f) + 1e-10))))

                assert selected.sum() == len(chosen) == expected

                configs.append((strategy, c, selected))

        for strategy, c, selected in configs:

            ranked = f.loc[selected].sort_values(
                ["tumor_score", "patch_id"],
                ascending=[False, True]
            ).index.to_numpy()

            used = np.zeros_like(tissue, dtype=bool)
            cap = int(max(B_BUDGETS) * tissue_pixels)

            accepted = []
            cumulative = []
            reviewed = 0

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
                cumulative.append(reviewed)

            accepted = np.asarray(accepted, dtype=int)
            cumulative = np.asarray(cumulative, dtype=np.int64)

            false_cumulative = np.cumsum(
                f.label.to_numpy()[accepted] == 0
            )

            first_hit = np.full(len(ref), np.inf)

            if len(accepted) and len(ref):
                hit = (
                    (points[:, 0][None, :] >= x[accepted, None])
                    & (points[:, 0][None, :] < (x+span)[accepted, None])
                    & (points[:, 1][None, :] >= y[accepted, None])
                    & (points[:, 1][None, :] < (y+span)[accepted, None])
                )

                found = hit.any(axis=0)
                first_hit[found] = hit[:, found].argmax(axis=0) + 1

            windows = f.iloc[accepted][
                ["patch_id", "slide_id", "x", "y",
                 "patch_size", "downsample", "tumor_score"]
            ].copy()

            windows["split"] = split
            windows["strategy"] = strategy
            windows["C"] = c
            windows["review_rank"] = np.arange(1, len(accepted)+1)
            windows["cumulative_tissue_pixels"] = cumulative
            windows["cumulative_review_fraction"] = cumulative / tissue_pixels

            window_rows.append(windows)

            for b in B_BUDGETS:
                limit = int(b * tissue_pixels)
                k = int(np.searchsorted(cumulative, limit, side="right"))

                actual = int(cumulative[k-1]) if k else 0
                false_windows = int(false_cumulative[k-1]) if k else 0
                detected = first_hit <= k

                assert actual <= limit

                slide_rows.append({
                    "slide_id": sid,
                    "split": split,
                    "strategy": strategy,
                    "C": c,
                    "B": b,
                    "scanned_fine": int(selected.sum()),
                    "total_fine": len(f),
                    "review_windows": k,
                    "tissue_pixels": tissue_pixels,
                    "reviewed_tissue_pixels": actual,
                    "actual_B": actual / tissue_pixels,
                    "candidate_limited": k == len(ranked) and actual < limit,
                    "total_components": len(ref),
                    "detected_components": int(detected.sum()),
                    "false_positive_windows": false_windows
                })

                part = ref[
                    ["slide_id", "component_id", "size_mm", "size_group"]
                ].copy()

                part["split"] = split
                part["strategy"] = strategy
                part["C"] = c
                part["B"] = b
                part["detected"] = detected

                component_rows.append(part)

        print(
            f"[{i}/{fine.slide_id.nunique()}] {sid} | "
            f"components={len(ref)} | PASS",
            flush=True
        )

    per_slide = pd.DataFrame(slide_rows)
    per_component = pd.concat(component_rows, ignore_index=True)
    review_windows = pd.concat(window_rows, ignore_index=True)

    keys = ["split", "strategy", "C", "B"]

    summary = per_slide.groupby(keys, as_index=False).agg(
        slides=("slide_id", "nunique"),
        scanned_fine=("scanned_fine", "sum"),
        total_fine=("total_fine", "sum"),
        mean_actual_B=("actual_B", "mean"),
        min_actual_B=("actual_B", "min"),
        candidate_limited_slides=("candidate_limited", "sum"),
        review_windows=("review_windows", "sum"),
        total_components=("total_components", "sum"),
        detected_components=("detected_components", "sum"),
        false_positive_windows=("false_positive_windows", "sum")
    )

    summary["detection_recall"] = (
        summary.detected_components / summary.total_components
    )

    summary["false_windows_per_slide"] = (
        summary.false_positive_windows / summary.slides
    )

    summary["fine_scan_savings"] = (
        1 - summary.scanned_fine / summary.total_fine
    )

    sizes = per_component.groupby(
        keys + ["size_group"], as_index=False
    ).agg(
        total_components=("component_id", "size"),
        detected_components=("detected", "sum")
    )

    sizes["detection_recall"] = (
        sizes.detected_components / sizes.total_components
    )

    baseline = sizes[sizes.strategy.eq("exhaustive")][
        ["B", "size_group", "detection_recall"]
    ].rename(columns={"detection_recall": "exhaustive_recall"})

    sizes = sizes.merge(
        baseline, on=["B", "size_group"], validate="many_to_one"
    )

    sizes["recall_gap_pp"] = (
        sizes.exhaustive_recall - sizes.detection_recall
    ) * 100

    out.mkdir(parents=True, exist_ok=False)

    summary.to_csv(out / "summary.csv", index=False)
    sizes.to_csv(out / "size_metrics.csv", index=False)
    per_slide.to_csv(out / "per_slide.csv", index=False)
    per_component.to_csv(out / "per_component.csv", index=False)
    review_windows.to_parquet(
        out / "ranked_review_windows.parquet", index=False
    )

    print("\n===== Primary Review Budget: B = 5% =====")

    view = summary[
        summary.B.eq(0.05)
        & summary.C.isin([0.10, 0.25, 0.50, 1.0])
    ]

    print(view[[
        "strategy", "C", "B", "mean_actual_B",
        "detected_components", "detection_recall",
        "false_windows_per_slide", "fine_scan_savings",
        "candidate_limited_slides"
    ]].sort_values(["C", "strategy"]).round(4).to_string(index=False))

    print("\n===== Small-Lesion Recall at B = 5% =====")

    view = sizes[
        sizes.B.eq(0.05)
        & sizes.C.isin([0.10, 0.25, 0.50, 1.0])
        & sizes.size_group.isin(["small", "very_small"])
    ]

    print(view[[
        "size_group", "strategy", "C",
        "total_components", "detected_components",
        "detection_recall", "recall_gap_pp"
    ]].sort_values(
        ["size_group", "C", "strategy"]
    ).round(4).to_string(index=False))

    print("\nPASS: All displayed tissue areas respect review budgets.")
    print("PASS: Saved", out)


if __name__ == "__main__":
    main()
