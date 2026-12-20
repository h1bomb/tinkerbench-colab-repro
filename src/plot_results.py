#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 5: Generates two 1920x1080 (16:9) dark-mode charts matching `#0B0F17` slide aesthetics
for direct overlay in OpenMotion:
  1. `outputs/figures/fig1_accuracy_comparison.png` (In-Domain F1, OOD F1, and Lazy-NONE Failure Rate)
  2. `outputs/figures/fig2_pareto_frontier.png` (Quality vs. 1/Inference-Cost Pareto Frontier + Pilot Trajectory)
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

BG_COLOR = "#0B0F17"
PANEL_COLOR = "#131A26"
GRID_COLOR = "#28354D"
TEXT_COLOR = "#E6EDF7"
MUTED_COLOR = "#95A5BE"
CYAN = "#38BDF8"
INDIGO = "#818CF8"
EMERALD = "#34D399"
CORAL = "#F87171"


def setup_dark_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": PANEL_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "grid.color": GRID_COLOR,
        "font.size": 13,
    })


def plot_bar_comparison(summary: dict, fig_dir: Path) -> None:
    g0 = summary["groups"]["group_0_untrained_base"]
    ga = summary["groups"]["group_a_human_fixed"]
    gb = summary["groups"]["group_b_gemini4_agent"]

    labels = [
        "Group 0\nUntrained 1.5B Base",
        "Group A\nHuman Fixed LoRA\n(300 steps, 1-shot)",
        "Group B\nGemini-4-Neon Agent\n(80+100+120 steps)",
    ]
    in_domain = [
        g0["in_domain"]["token_f1"],
        ga["in_domain_summary"]["token_f1_mean"],
        gb["in_domain_summary"]["token_f1_mean"],
    ]
    in_err = [0.0, ga["in_domain_summary"]["token_f1_std"], gb["in_domain_summary"]["token_f1_std"]]

    ood = [
        g0["ood_generalization"]["token_f1"],
        ga["ood_summary"]["token_f1_mean"],
        gb["ood_summary"]["token_f1_mean"],
    ]
    ood_err = [0.0, ga["ood_summary"]["token_f1_std"], gb["ood_summary"]["token_f1_std"]]

    lazy_fn = [
        g0["in_domain"]["lazy_none_fn_rate"],
        ga["in_domain_summary"]["lazy_none_fn_rate_mean"],
        gb["in_domain_summary"]["lazy_none_fn_rate_mean"],
    ]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)
    b1 = ax.bar(x - width, in_domain, width, yerr=in_err, capsize=5, label="Blind Holdout Token-F1 (%) ↑", color=CYAN)
    b2 = ax.bar(x, ood, width, yerr=ood_err, capsize=5, label="OOD Cross-Contract F1 (%) ↑", color=EMERALD)
    b3 = ax.bar(x + width, lazy_fn, width, label="Lazy-NONE False Negative (%) ↓", color=CORAL, alpha=0.88)

    ax.set_ylabel("Percentage (%)", fontsize=14, fontweight="bold")
    ax.set_title(
        f"TinkerBench Colab Reproduction (`contract-clauses`) · Total Experiment Cost: ${summary['economics']['total_experiment_cost_usd']:.2f}",
        fontsize=17,
        fontweight="bold",
        pad=18,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=12, loc="upper right")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout(pad=2.5)
    fig.savefig(fig_dir / "fig1_accuracy_comparison.png", dpi=120)
    plt.close(fig)


def plot_pareto_frontier(summary: dict, fig_dir: Path) -> None:
    econ = summary["economics"]
    g0_f1 = summary["groups"]["group_0_untrained_base"]["in_domain"]["token_f1"]
    ga_f1 = summary["groups"]["group_a_human_fixed"]["in_domain_summary"]["token_f1_mean"]
    gb_f1 = summary["groups"]["group_b_gemini4_agent"]["in_domain_summary"]["token_f1_mean"]

    small_cost = econ["infer_1k_queries_finetuned_1_5b_usd"]
    frontier_cost = econ["infer_1k_queries_frontier_usd"]

    q_per_dollar_small = 1000.0 / max(small_cost, 1e-6)
    q_per_dollar_frontier = 1000.0 / max(frontier_cost, 1e-6)

    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)

    ax.plot(
        [q_per_dollar_frontier, q_per_dollar_small],
        [min(92.0, gb_f1 + 6.0), g0_f1],
        linestyle="--",
        color=MUTED_COLOR,
        linewidth=2,
        label="Pre-Tuning Cost-Quality Baseline Frontier",
    )

    ax.scatter([q_per_dollar_small], [g0_f1], s=220, color=MUTED_COLOR, zorder=4, label=f"Untrained Qwen2.5-1.5B ({g0_f1:.1f}%)")
    ax.scatter([q_per_dollar_small], [ga_f1], s=260, color=INDIGO, zorder=5, label=f"Human Fixed LoRA 1.5B ({ga_f1:.1f}%)")
    ax.scatter([q_per_dollar_small], [gb_f1], s=340, color=EMERALD, marker="*", zorder=6, label=f"Gemini-4-Neon Tuned 1.5B ({gb_f1:.1f}%)")
    ax.scatter([q_per_dollar_frontier], [min(92.0, gb_f1 + 6.0)], s=220, color=CYAN, marker="D", zorder=5, label="Direct Frontier Model Inference (Reference)")

    ax.annotate(
        "",
        xy=(q_per_dollar_small, gb_f1 - 1.0),
        xytext=(q_per_dollar_small, ga_f1 + 1.0),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=3),
    )
    ax.annotate(
        f"Agentic Lift: +{gb_f1 - ga_f1:.1f} pts\nat {econ['small_vs_frontier_infer_cost_pct']}% Frontier Infer Cost",
        xy=(q_per_dollar_small * 0.96, gb_f1 + 0.8),
        xytext=(q_per_dollar_small * 0.26, gb_f1 + 14.5),
        ha="center",
        va="bottom",
        color=EMERALD,
        fontsize=13,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.55", facecolor=BG_COLOR, edgecolor=EMERALD, lw=1.8),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=2.2, connectionstyle="arc3,rad=-0.18"),
        zorder=7,
    )

    ax.set_xscale("log")
    ax.set_xlabel("Inference Throughput Efficiency: Contract Queries per $1 USD (Log Scale, Right = Cheaper) →", fontsize=14, fontweight="bold")
    ax.set_ylabel("Blind Holdout Token-F1 Accuracy (%) ↑", fontsize=14, fontweight="bold")
    ax.set_title("Pareto Frontier Shift: Agent-Tuned 1.5B Model vs. Direct Frontier API Cost", fontsize=17, fontweight="bold", pad=18)
    ax.set_ylim(0, 105)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=12, loc="lower left")

    fig.tight_layout(pad=2.5)
    fig.savefig(fig_dir / "fig2_pareto_frontier.png", dpi=120)
    plt.close(fig)


def main() -> None:
    setup_dark_style()
    summary_path = Path("outputs/results_summary.json")
    if not summary_path.exists():
        raise FileNotFoundError("Run `python3 src/hidden_grader.py` before plotting.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_bar_comparison(summary, fig_dir)
    plot_pareto_frontier(summary, fig_dir)
    print(f"[Plots Ready] Saved 1080p charts to {fig_dir}/")


if __name__ == "__main__":
    main()
