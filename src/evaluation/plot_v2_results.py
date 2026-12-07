from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("results/evaluation/v2")
OUT = ROOT / "figures"

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.axisbelow": True
})

colors = {
    "greedy": "#2563EB",
    "hybrid": "#059669",
    "random": "#94A3B8",
    "exhaustive": "#334155"
}

strategies = ["random", "hybrid", "greedy", "exhaustive"]

size = pd.read_csv(
    ROOT / "test_review_budget/size_metrics.csv"
)

boot = pd.read_csv(
    ROOT / "test_bootstrap/recall_confidence_intervals.csv"
)

paired = pd.read_csv(
    ROOT / "test_bootstrap/paired_comparisons.csv"
)

runtime = pd.read_csv(
    ROOT / "test_live_benchmark/benchmark_summary.csv"
).set_index("strategy")

small = (
    size[size.size_group.isin(["small", "very_small"])]
    .groupby(["strategy", "C", "B"], as_index=False)
    [["total_components", "detected_components"]].sum()
)

small["recall"] = (
    small.detected_components / small.total_components
)

def save(fig, name):
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            bbox_inches="tight",
            facecolor="white"
        )
    plt.close(fig)
    print("PASS:", name)


# Figure 1: Compute budget vs small-lesion recall
fig, ax = plt.subplots(figsize=(8, 5))

part = small[np.isclose(small.B, 0.05)]

for strategy in strategies[:-1]:
    p = part[part.strategy.eq(strategy)].sort_values("C")

    ax.plot(
        p.C * 100,
        p.recall * 100,
        marker="o",
        linewidth=2.3,
        color=colors[strategy],
        label=strategy.title()
    )

baseline = part[part.strategy.eq("exhaustive")].recall.iloc[0] * 100

ax.axhline(
    baseline,
    linestyle="--",
    color=colors["exhaustive"],
    label="Exhaustive (C=100%)"
)

ax.set(
    xlabel="Fine-patch compute budget C (%)",
    ylabel="Small-lesion recall (%)",
    title="Detection under a fixed 5% tissue-review budget",
    ylim=(0, 100)
)

ax.legend()
save(fig, "01_compute_budget_recall")


# Figure 2: Tissue review budget vs recall
fig, ax = plt.subplots(figsize=(8, 5))

for strategy in strategies:
    c = 1.0 if strategy == "exhaustive" else 0.5

    p = small[
        small.strategy.eq(strategy)
        & np.isclose(small.C, c)
    ].sort_values("B")

    ax.plot(
        p.B * 100,
        p.recall * 100,
        marker="o",
        linewidth=2.3,
        color=colors[strategy],
        label=f"{strategy.title()} (C={c:.0%})"
    )

ax.set(
    xlabel="Tissue-review budget B (%)",
    ylabel="Small-lesion recall (%)",
    title="Effect of tissue-review budget",
    ylim=(0, 100)
)

ax.set_xticks([1, 5, 10])
ax.legend()
save(fig, "02_tissue_review_budget")


# Figure 3: Recall by lesion size
fig, ax = plt.subplots(figsize=(9, 5))

groups = ["very_small", "small", "large"]
labels = ["<0.2 mm", "0.2-2 mm", ">2 mm"]

x = np.arange(len(groups))
width = 0.19

for i, strategy in enumerate(strategies):
    c = 1.0 if strategy == "exhaustive" else 0.5

    p = size[
        size.strategy.eq(strategy)
        & np.isclose(size.C, c)
        & np.isclose(size.B, 0.05)
    ].set_index("size_group").reindex(groups)

    bars = ax.bar(
        x + (i - 1.5) * width,
        p.detection_recall * 100,
        width,
        color=colors[strategy],
        label=strategy.title()
    )

    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)

ax.set_xticks(x, labels)

ax.set(
    xlabel="Image-derived lesion size",
    ylabel="Lesion recall (%)",
    title="Detection performance by lesion size",
    ylim=(0, 110)
)

ax.legend(ncol=2)
save(fig, "03_lesion_size_comparison")


# Figure 4: Primary endpoint with bootstrap confidence intervals
fig, ax = plt.subplots(figsize=(8, 5))

p = boot[
    boot.size_group.eq("small_all")
].set_index("strategy").reindex(strategies)

values = p.recall.to_numpy() * 100

errors = np.vstack([
    p.recall - p.ci95_low,
    p.ci95_high - p.recall
]) * 100

bars = ax.bar(
    [s.title() for s in strategies],
    values,
    color=[colors[s] for s in strategies],
    yerr=errors,
    capsize=5
)

ax.bar_label(
    bars,
    labels=[f"{v:.2f}%" for v in values],
    label_type="center",
    color="white",
    fontsize=11,
    fontweight="bold"
)

ax.set(
    ylabel="Small-lesion recall (%)",
    title="Primary endpoint with 95% slide-bootstrap CIs",
    ylim=(0, 105)
)

save(fig, "04_primary_endpoint_ci")


# Figure 5: Paired recall differences
fig, ax = plt.subplots(figsize=(9, 4.5))

order = [
    "exhaustive_minus_greedy",
    "greedy_minus_random",
    "hybrid_minus_greedy"
]

p = paired[
    paired.size_group.eq("small_all")
].set_index("comparison").reindex(order)

values = p.difference_pp.to_numpy()

errors = np.vstack([
    p.difference_pp - p.ci95_low_pp,
    p.ci95_high_pp - p.difference_pp
])

ax.errorbar(
    values,
    np.arange(3),
    xerr=errors,
    fmt="o",
    color=colors["greedy"],
    capsize=5,
    markersize=7
)

ax.axvline(0, color="black", linestyle="--", linewidth=1)

ax.set_yticks(
    np.arange(3),
    ["Exhaustive - Greedy", "Greedy - Random", "Hybrid - Greedy"]
)

ax.invert_yaxis()

ax.set(
    xlabel="Recall difference (percentage points)",
    title="Paired slide-level bootstrap comparisons"
)

save(fig, "05_paired_recall_differences")


# Figure 6: Live inference runtime
fig, ax = plt.subplots(figsize=(8, 5))

order = ["exhaustive", "greedy", "hybrid"]
p = runtime.reindex(order)

bars = ax.bar(
    [s.title() for s in order],
    p.runtime_mean_s,
    yerr=p.runtime_std_s,
    capsize=6,
    color=[colors[s] for s in order]
)

for bar, (_, row) in zip(bars, p.iterrows()):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + row.runtime_std_s + 5,
        f"{row.runtime_mean_s:.1f}s\n{row.speedup:.2f}x",
        ha="center"
    )

ax.set(
    ylabel="Runtime (seconds)",
    title="Live inference benchmark: 34 held-out slides",
    ylim=(0, p.runtime_mean_s.max() * 1.25)
)

save(fig, "06_live_runtime")


# Figure 7: Actual model patch evaluations
fig, ax = plt.subplots(figsize=(8, 5))

fine = p.fine_patches.to_numpy()
coarse = p.coarse_patches.to_numpy()

ax.bar(
    [s.title() for s in order],
    fine,
    color="#2563EB",
    label="Fine patches"
)

ax.bar(
    [s.title() for s in order],
    coarse,
    bottom=fine,
    color="#F59E0B",
    label="Coarse patches"
)

for i, total in enumerate(fine + coarse):
    ax.text(
        i,
        total + 4000,
        f"{int(total):,}",
        ha="center"
    )

ax.set(
    ylabel="Number of model patch evaluations",
    title="Computational workload by strategy",
    ylim=(0, max(fine + coarse) * 1.2)
)

ax.legend()
save(fig, "07_compute_workload")

print("\nPASS: All 7 figures generated.")
print("Output:", OUT.resolve())
