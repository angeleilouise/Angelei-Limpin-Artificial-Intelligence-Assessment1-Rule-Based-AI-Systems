"""
All report graphs for the rule-based healthy-eating classifier, in one file.

Produces:
  metrics_and_distribution_bars.png  - bar charts: metrics + test distribution
  table2_performance_heatmap.png     - Table 2 as a shaded grid
  fig5_model1_test_results.png       - Model 1 results on the 400 test items
  fig6_model2_test_results.png       - Model 2 results on the 400 test items
  entire_dataset_classification.png  - both models on all 2,000 food items
"""

import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# DATA FROM THE RUN
# --------------------------------------------------

METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]
MODEL1_SCORES = [0.9321, 0.5238, 0.9167, 0.6667]
MODEL2_SCORES = [0.9855, 1.0000, 0.8000, 0.8889]

CATEGORIES = ["Healthy", "Unhealthy", "Grey Zone"]

# Test set (400 records)
MODEL1_TEST = [21, 141, 238]
MODEL2_TEST = [4, 65, 331]

# Entire dataset (2,000 records)
MODEL1_ALL = [173, 682, 1145]
MODEL2_ALL = [27, 324, 1649]

TEST_TOTAL = 400


# --------------------------------------------------
# STYLE
# --------------------------------------------------

COLORS = {
    "Healthy": "#2e9e4f",
    "Unhealthy": "#e05252",
    "Grey Zone": "#b0b0b0",
}
TEXT = "#191919"
TEXT_MUTED = "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": TEXT,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


# --------------------------------------------------
# BAR CHARTS (from the earlier graph.py)
# --------------------------------------------------

def draw_bar_charts(path="metrics_and_distribution_bars.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    width = 0.35

    def autolabel(rects, ax):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.2f}",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)

    # Chart 1: performance metrics
    x = np.arange(len(METRICS))
    r1 = ax1.bar(x - width / 2, MODEL1_SCORES, width,
                 label="Model 1", color="#3498db")
    r2 = ax1.bar(x + width / 2, MODEL2_SCORES, width,
                 label="Model 2", color="#e74c3c")
    ax1.set_ylabel("Score")
    ax1.set_title("Model Performance Metrics Comparison")
    ax1.set_xticks(x)
    ax1.set_xticklabels(METRICS)
    ax1.set_ylim(0, 1.1)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.7)
    autolabel(r1, ax1)
    autolabel(r2, ax1)

    # Chart 2: test-set classification distribution (%), from the counts
    x = np.arange(len(CATEGORIES))
    d1 = [c / TEST_TOTAL * 100 for c in MODEL1_TEST]
    d2 = [c / TEST_TOTAL * 100 for c in MODEL2_TEST]
    r3 = ax2.bar(x - width / 2, d1, width, label="Model 1", color="#2980b9")
    r4 = ax2.bar(x + width / 2, d2, width, label="Model 2", color="#c0392b")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Test Data Classification Distribution")
    ax2.set_xticks(x)
    ax2.set_xticklabels(CATEGORIES)
    ax2.set_ylim(0, 100)
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.7)
    autolabel(r3, ax2)
    autolabel(r4, ax2)

    fig.tight_layout()
    fig.savefig(path)
    plt.show()
    return path


# --------------------------------------------------
# TABLE 2 AS A HEATMAP (confusion-matrix style)
# --------------------------------------------------

def draw_table2_heatmap(path="table2_performance_heatmap.png"):
    data = np.array([MODEL1_SCORES, MODEL2_SCORES]).T * 100  # rows=metrics
    models = ["Model 1", "Model 2"]

    fig, ax = plt.subplots(figsize=(6.2, 6))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=100, aspect="auto")

    # Values in each cell; white text on dark cells
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            txt = "100%" if round(v, 2) == 100 else f"{v:.2f}%"
            ax.text(j, i, txt, ha="center", va="center", fontsize=14,
                    color="white" if v > 60 else TEXT)

    ax.set_xticks(range(len(models)), labels=models, fontsize=12)
    ax.set_yticks(range(len(METRICS)), labels=METRICS, fontsize=12)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Model", fontsize=12, labelpad=10)
    ax.set_ylabel("Metric", fontsize=12)

    # Thin white gaps between cells
    ax.set_xticks(np.arange(-.5, data.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, data.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
    cbar.set_label("Score (%)")
    cbar.outline.set_visible(False)

    fig.savefig(path)
    plt.show()
    return path


# --------------------------------------------------
# PIE CHART HELPER
# --------------------------------------------------

def draw_pie(ax, counts, title=None, show_names=False):
    total = sum(counts)
    colors = [COLORS[c] for c in CATEGORIES]

    wedges, _ = ax.pie(
        counts,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )

    # Labels: inside the wedge when it is big enough, outside otherwise
    for wedge, count, name in zip(wedges, counts, CATEGORIES):
        share = count / total * 100
        label = f"{count:,}\n({share:.2f}%)"
        if show_names:
            label = f"{name}\n{label}"

        angle = (wedge.theta1 + wedge.theta2) / 2

        x, y = np.cos(np.radians(angle)), np.sin(np.radians(angle))

        if share >= 10:
            ax.text(0.6 * x, 0.6 * y, label, ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if name != "Grey Zone" else TEXT)
        else:
            ax.annotate(
                label,
                xy=(0.98 * x, 0.98 * y),
                xytext=(1.28 * x, 1.18 * y),
                ha="left" if x >= 0 else "right", va="center",
                fontsize=10, fontweight="bold", color=TEXT,
                arrowprops={"arrowstyle": "-", "color": TEXT_MUTED,
                            "linewidth": 0.8},
            )

    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    return wedges


def add_legend(fig_or_ax, wedges, **kw):
    fig_or_ax.legend(wedges, CATEGORIES, frameon=False, fontsize=10, **kw)


# --------------------------------------------------
# FIGURES 5 AND 6: TEST-SET RESULTS
# --------------------------------------------------

def draw_test_pie(counts, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    wedges = draw_pie(ax, counts)
    add_legend(ax, wedges, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.savefig(path)
    plt.show()
    return path


# --------------------------------------------------
# ENTIRE DATASET: BOTH MODELS SIDE BY SIDE
# --------------------------------------------------

def draw_entire_dataset(path="entire_dataset_classification.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.4))

    wedges = draw_pie(ax1, MODEL1_ALL,
                      title=f"Model 1 – Entire Dataset Classification\n"
                            f"Total: {sum(MODEL1_ALL):,} food items",
                      show_names=True)
    draw_pie(ax2, MODEL2_ALL,
             title=f"Model 2 – Entire Dataset Classification\n"
                   f"Total: {sum(MODEL2_ALL):,} food items",
             show_names=True)

    add_legend(fig, wedges, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.show()
    return path


if __name__ == "__main__":
    print(draw_bar_charts())
    print(draw_table2_heatmap())
    print(draw_test_pie(MODEL1_TEST, "fig5_model1_test_results.png"))
    print(draw_test_pie(MODEL2_TEST, "fig6_model2_test_results.png"))
    print(draw_entire_dataset())