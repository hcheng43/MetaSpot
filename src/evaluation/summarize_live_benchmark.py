from pathlib import Path
import numpy as np
import pandas as pd

BENCH = Path("results/pipeline/v2/test_benchmark")
EVAL = Path("results/evaluation/v2")
OUT = EVAL / "test_live_benchmark"
STRATEGIES = ["exhaustive", "greedy", "hybrid"]

def main():
    cached = pd.read_parquet(
        "results/inference/v2/test_fine.parquet"
    )

    selections = pd.read_parquet(
        "results/inference/v2/test_selections.parquet"
    )

    review = pd.read_csv(
        EVAL / "test_review_budget/per_slide.csv"
    )

    assert len(cached) == 231708
    assert cached.patch_id.is_unique

    summaries = []
    checks = []

    for strategy in STRATEGIES:
        budget = 1.0 if strategy == "exhaustive" else 0.5

        if strategy == "exhaustive":
            reference = cached.copy()
        else:
            ids = selections.loc[
                selections.strategy.eq(strategy)
                & np.isclose(selections.budget, budget),
                "patch_id"
            ]

            reference = cached[
                cached.patch_id.isin(ids)
            ].copy()

        expected = 231708 if strategy == "exhaustive" else 115845
        assert len(reference) == expected

        review_counts = review.loc[
            review.strategy.eq(strategy)
            & np.isclose(review.C, budget)
            & np.isclose(review.B, 0.05)
        ].set_index("slide_id").review_windows

        assert len(review_counts) == 34

        ref_rank = reference.sort_values(
            ["slide_id", "tumor_score", "patch_id"],
            ascending=[True, False, True]
        ).groupby("slide_id").patch_id.apply(list)

        for run in [1, 2, 3]:
            folder = BENCH / f"{strategy}_run{run}"

            summary = pd.read_csv(folder / "summary.csv")
            summary["run"] = run

            assert len(summary) == 1
            assert summary.strategy.eq(strategy).all()
            assert summary.scanned_fine.eq(expected).all()
            assert summary.workers.eq(4).all()
            assert summary.cpu_threads.eq(1).all()
            assert np.isclose(summary.fine_score_threshold, 0.95).all()

            summaries.append(summary)

            live = pd.read_parquet(folder / "fine_scores.parquet")

            assert live.patch_id.is_unique
            assert len(live) == expected

            matched = reference[["patch_id", "tumor_score"]].merge(
                live[["patch_id", "tumor_score"]],
                on="patch_id",
                suffixes=("_cached", "_live"),
                validate="one_to_one"
            )

            diff = np.abs(
                matched.tumor_score_cached
                - matched.tumor_score_live
            )

            threshold_mismatches = (
                matched.tumor_score_cached.ge(0.95)
                != matched.tumor_score_live.ge(0.95)
            ).sum()

            live_rank = live.sort_values(
                ["slide_id", "tumor_score", "patch_id"],
                ascending=[True, False, True]
            ).groupby("slide_id").patch_id.apply(list)

            same_review_set = 0
            same_review_prefix = 0

            for slide, n in review_counts.items():
                n = int(n)

                a = ref_rank.get(slide, [])
                b = live_rank.get(slide, [])

                same_review_set += (
                    set(a[:n]) == set(b[:n])
                )

                same_review_prefix += (
                    a[:n + 1] == b[:n + 1]
                )

            checks.append({
                "strategy": strategy,
                "run": run,
                "expected_patches": expected,
                "matched_patches": len(matched),
                "identical_selection": len(matched) == expected,
                "mean_score_difference": float(diff.mean()),
                "max_score_difference": float(diff.max()),
                "threshold_mismatches": int(threshold_mismatches),
                "slides_with_same_review_set": same_review_set,
                "slides_with_same_review_prefix": same_review_prefix
            })

    runs = pd.concat(summaries, ignore_index=True)
    assert len(runs) == 9

    metrics = runs.groupby("strategy").agg(
        repetitions=("pipeline_s", "count"),
        runtime_mean_s=("pipeline_s", "mean"),
        runtime_std_s=("pipeline_s", "std"),
        runtime_min_s=("pipeline_s", "min"),
        runtime_max_s=("pipeline_s", "max"),
        coarse_inference_mean_s=("coarse_inference_s", "mean"),
        fine_inference_mean_s=("fine_inference_s", "mean"),
        fine_patches=("scanned_fine", "mean"),
        coarse_patches=("coarse_scans", "mean"),
        fine_scan_savings=("fine_scan_savings", "mean"),
        total_patch_eval_savings=("patch_eval_savings_proxy", "mean"),
        patch_recall=("detection_recall", "mean"),
        patch_precision=("precision", "mean"),
        peak_gpu_allocated_gib=("peak_gpu_allocated_gib", "max"),
        peak_gpu_reserved_gib=("peak_gpu_reserved_gib", "max"),
        peak_cpu_rss_gib=("peak_process_tree_rss_gib", "max")
    ).reindex(STRATEGIES)

    baseline = metrics.loc["exhaustive", "runtime_mean_s"]

    metrics["speedup"] = baseline / metrics.runtime_mean_s

    metrics["runtime_savings_pct"] = (
        1 - metrics.runtime_mean_s / baseline
    ) * 100

    metrics["slides_per_minute"] = (
        34 * 60 / metrics.runtime_mean_s
    )

    consistency = pd.DataFrame(checks)

    OUT.mkdir(parents=True, exist_ok=True)

    runs.to_csv(OUT / "all_runs.csv", index=False)
    metrics.to_csv(OUT / "benchmark_summary.csv")
    consistency.to_csv(OUT / "live_consistency.csv", index=False)

    print("\n===== Final Runtime Benchmark =====")
    print(metrics[[
        "repetitions",
        "runtime_mean_s",
        "runtime_std_s",
        "speedup",
        "runtime_savings_pct",
        "slides_per_minute"
    ]].round(4).to_string())

    print("\n===== Memory and Compute =====")
    print(metrics[[
        "fine_patches",
        "coarse_patches",
        "total_patch_eval_savings",
        "peak_gpu_allocated_gib",
        "peak_gpu_reserved_gib",
        "peak_cpu_rss_gib"
    ]].round(4).to_string())

    print("\n===== Live vs Cached Consistency =====")
    print(consistency.round(8).to_string(index=False))

    print("\nAll selections identical:",
          consistency.identical_selection.all())

    print("All threshold decisions identical:",
          consistency.threshold_mismatches.eq(0).all())

    print("All review prefixes identical:",
          consistency.slides_with_same_review_prefix.eq(34).all())

    print("\nPASS: Saved", OUT)


if __name__ == "__main__":
    main()
