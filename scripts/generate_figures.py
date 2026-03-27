"""
Generate figures for the RAGAS module.

Produces:
  - docs/images/ragas_metrics.png      -- 4 RAGAS metrics with formulas
  - docs/images/metric_scores.png      -- Radar chart across configurations
  - docs/images/config_comparison.png  -- Grouped bar chart of configs
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
BG = "#1a1a2e"
COLORS = ["#4f7cac", "#5a9e8f", "#9b6b9e", "#c47e3a", "#b85450"]
TEXT_COLOR = "#e0e0e0"
GRID_COLOR = "#2a2a4e"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "text.color": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "grid.color": GRID_COLOR,
    "font.family": "sans-serif",
    "font.size": 11,
})

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 1: RAGAS Metrics Diagram
# ---------------------------------------------------------------------------
def make_ragas_metrics():
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("RAGAS: Four Core Metrics for RAG Pipeline Evaluation",
                 fontsize=15, fontweight="bold", y=0.99)

    metrics = [
        {
            "name": "Faithfulness",
            "formula": "claims_supported / total_claims",
            "target": "> 0.85",
            "measures": "Is the answer grounded\nin retrieved context?",
            "failure": "Low = hallucination risk.\nModel generating claims\nnot in context.",
            "color": COLORS[0],
        },
        {
            "name": "Answer Relevancy",
            "formula": "mean(cos_sim(Q, Q'_i))",
            "target": "> 0.80",
            "measures": "Does the answer address\nthe original question?",
            "failure": "Low = off-topic answers.\nModel rambling or\nanswering wrong question.",
            "color": COLORS[1],
        },
        {
            "name": "Context Precision",
            "formula": "\u03A3(precision@k \u00D7 rel_k) / |rel|",
            "target": "> 0.75",
            "measures": "Are retrieved contexts\nrelevant to the question?",
            "failure": "Low = noisy retrieval.\nIrrelevant docs confusing\nthe generator.",
            "color": COLORS[2],
        },
        {
            "name": "Context Recall",
            "formula": "gt_attributable / total_gt",
            "target": "> 0.80",
            "measures": "Does context contain all\nneeded information?",
            "failure": "Low = missing docs.\nRetriever not finding\nrelevant guidelines.",
            "color": COLORS[3],
        },
    ]

    for ax, metric in zip(axes.flat, metrics):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Title
        ax.text(5, 9.2, metric["name"], ha="center", va="center",
                fontsize=14, fontweight="bold", color=metric["color"])

        # Target badge
        badge = FancyBboxPatch(
            (3.2, 8.0), 3.6, 0.8,
            boxstyle="round,pad=0.15",
            facecolor=metric["color"],
            edgecolor="white",
            linewidth=1.5,
            alpha=0.8,
        )
        ax.add_patch(badge)
        ax.text(5, 8.4, f"Target: {metric['target']}", ha="center", va="center",
                fontsize=10, fontweight="bold", color="white")

        # Formula
        formula_box = FancyBboxPatch(
            (1, 6.4), 8, 1.2,
            boxstyle="round,pad=0.15",
            facecolor="#2a2a4e",
            edgecolor=metric["color"],
            linewidth=1.5,
            alpha=0.7,
        )
        ax.add_patch(formula_box)
        ax.text(5, 7.0, metric["formula"], ha="center", va="center",
                fontsize=10, fontfamily="monospace", color=metric["color"])

        # What it measures
        ax.text(5, 5.2, "What it measures:", ha="center", va="center",
                fontsize=9, fontweight="bold", color=TEXT_COLOR, alpha=0.7)
        ax.text(5, 4.2, metric["measures"], ha="center", va="center",
                fontsize=9, color=TEXT_COLOR)

        # When it fails
        ax.text(5, 2.8, "When it fails:", ha="center", va="center",
                fontsize=9, fontweight="bold", color=COLORS[4], alpha=0.7)
        ax.text(5, 1.6, metric["failure"], ha="center", va="center",
                fontsize=8, color=COLORS[4], alpha=0.8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "ragas_metrics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {OUT_DIR / 'ragas_metrics.png'}")


# ---------------------------------------------------------------------------
# Figure 2: Radar Chart
# ---------------------------------------------------------------------------
def make_metric_scores():
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    categories = ["Faithfulness", "Answer\nRelevancy", "Context\nPrecision", "Context\nRecall"]
    N = len(categories)

    configs = {
        "Baseline v1": [0.78, 0.82, 0.65, 0.72],
        "Optimized v2": [0.87, 0.85, 0.81, 0.84],
        "Hybrid v3": [0.91, 0.88, 0.86, 0.89],
    }

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    ax.set_facecolor(BG)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, fontweight="bold")

    ax.set_rlabel_position(0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"],
                        fontsize=8, color=TEXT_COLOR, alpha=0.6)
    ax.set_ylim(0, 1.05)

    ax.spines["polar"].set_color(GRID_COLOR)
    ax.grid(color=GRID_COLOR, linewidth=0.5, alpha=0.5)
    ax.tick_params(colors=TEXT_COLOR)

    config_colors = [COLORS[0], COLORS[1], COLORS[3]]
    for (name, values), color in zip(configs.items(), config_colors):
        values_plot = values + values[:1]
        ax.plot(angles, values_plot, "o-", linewidth=2, label=name,
                color=color, markersize=6, alpha=0.9)
        ax.fill(angles, values_plot, alpha=0.1, color=color)

    ax.set_title("RAGAS Metrics Across RAG Configurations",
                 fontsize=14, fontweight="bold", pad=25)

    legend = ax.legend(loc="lower right", bbox_to_anchor=(1.25, -0.05),
                       framealpha=0.3, fontsize=10,
                       facecolor=BG, edgecolor=GRID_COLOR)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    fig.savefig(OUT_DIR / "metric_scores.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {OUT_DIR / 'metric_scores.png'}")


# ---------------------------------------------------------------------------
# Figure 3: Config Comparison (Grouped Bar)
# ---------------------------------------------------------------------------
def make_config_comparison():
    fig, ax = plt.subplots(figsize=(13, 7))

    configs = ["Baseline v1", "Optimized v2", "Hybrid v3"]
    metrics = ["Faithfulness", "Answer\nRelevancy", "Context\nPrecision", "Context\nRecall"]

    data = np.array([
        [0.78, 0.82, 0.65, 0.72],  # Baseline
        [0.87, 0.85, 0.81, 0.84],  # Optimized
        [0.91, 0.88, 0.86, 0.89],  # Hybrid
    ])

    x = np.arange(len(metrics))
    bar_width = 0.22
    config_colors = [COLORS[0], COLORS[1], COLORS[3]]

    for i, (config, color) in enumerate(zip(configs, config_colors)):
        offset = (i - 1) * bar_width
        bars = ax.bar(
            x + offset, data[i], bar_width,
            label=config, color=color, alpha=0.85,
            edgecolor="white", linewidth=0.5,
        )
        for bar, val in zip(bars, data[i]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.2f}",
                ha="center", va="bottom",
                fontsize=8, color=color, fontweight="bold",
            )

    # Threshold lines
    thresholds = {
        "Faithfulness": 0.85,
        "Answer\nRelevancy": 0.80,
        "Context\nPrecision": 0.75,
        "Context\nRecall": 0.80,
    }

    for idx, (metric, threshold) in enumerate(thresholds.items()):
        ax.plot(
            [idx - 0.4, idx + 0.4], [threshold, threshold],
            color=COLORS[4], linewidth=1.5, linestyle="--", alpha=0.5,
        )

    ax.text(3.45, 0.81, "Thresholds", fontsize=8, color=COLORS[4], alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("RAG Configuration Comparison: RAGAS Metrics",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_ylim(0, 1.05)

    ax.legend(loc="upper left", framealpha=0.3, fontsize=10,
              facecolor=BG, edgecolor=GRID_COLOR)

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    # Delta annotations
    for j in range(len(metrics)):
        delta = data[2, j] - data[0, j]
        ax.annotate(
            f"+{delta:.2f}",
            xy=(j + bar_width, data[2, j]),
            xytext=(j + bar_width + 0.15, data[2, j] + 0.04),
            fontsize=7, color=COLORS[1], alpha=0.8,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "config_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {OUT_DIR / 'config_comparison.png'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Generating figures for 10-ragas...")
    make_ragas_metrics()
    make_metric_scores()
    make_config_comparison()
    print("Done.")
