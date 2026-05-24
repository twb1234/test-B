"""Q4 可视化：情景对比、定价热力图 — Nature 风格。"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from src.viz.common import (figdir, figsize_mm, add_panel_labels,
                             NPG_COLORS, NPG_CMAP_SEQ)
from src.config import TABLES_DIR


def plot_scenario_comparison():
    """2×3 子图，5 情景对比；加 a/b/c/d/e/f。"""
    df = pd.read_csv(TABLES_DIR / "q4_sensitivity_comparison.csv")
    fig, axes = plt.subplots(2, 3, figsize=figsize_mm(183, 130))
    sc = df["scenario"]
    colors = NPG_COLORS[:len(df)]

    axes[0, 0].bar(sc, df["n_sites"], color=colors,
                    edgecolor="black", linewidth=0.4)
    axes[0, 0].set_title("站点数量")
    axes[0, 0].set_ylim(0, max(df["n_sites"]) + 1)

    axes[0, 1].bar(sc, df["coverage"] * 100, color=colors,
                    edgecolor="black", linewidth=0.4)
    axes[0, 1].set_title("覆盖率 (%)")
    axes[0, 1].set_ylim(0, 105)

    axes[0, 2].bar(sc, df["avg_satisfaction"], color=colors,
                    edgecolor="black", linewidth=0.4)
    axes[0, 2].axhline(0.60, color="black", linestyle=":", linewidth=0.6,
                        label="下限 0.60")
    axes[0, 2].set_title("加权平均满意度")
    axes[0, 2].set_ylim(0.55, 1.05)
    axes[0, 2].legend(loc="lower right")

    axes[1, 0].bar(sc, df["total_subsidy_yuan"] / 1e4, color=colors,
                    edgecolor="black", linewidth=0.4)
    axes[1, 0].set_title("政府补贴总额 (万元/年)")

    axes[1, 1].bar(sc, df["total_profit_yuan"] / 1e4, color=colors,
                    edgecolor="black", linewidth=0.4)
    axes[1, 1].axhline(0, color="black", linewidth=0.5)
    axes[1, 1].set_title("总年度利润 (万元)")

    axes[1, 2].bar(sc, df["avg_price_pct_of_base"], color=colors,
                    edgecolor="black", linewidth=0.4)
    axes[1, 2].axhline(100, color="#E64B35", linestyle="--", linewidth=0.8,
                        label="基准价 100%")
    axes[1, 2].set_title("平均定价（占基准价 %）")
    axes[1, 2].set_ylim(0, 110)
    axes[1, 2].legend(loc="lower right")

    for ax in axes.flat:
        ax.tick_params(axis="x", rotation=20)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
        ax.set_axisbelow(True)
    add_panel_labels(axes)
    plt.tight_layout()
    plt.savefig(figdir() / "q4_sensitivity.png")
    plt.close()


def plot_pricing_heatmap():
    """单面板热力图：情景/站点 × 服务 → 价格比。"""
    df = pd.read_csv(TABLES_DIR / "q4_pricing_by_scenario.csv")
    df["price_pct"] = df["price"] / df["base_price"].replace(0, np.nan) * 100
    df["site_label"] = df["scenario"] + "/" + df["site"]
    pivot = df.pivot_table(index="service", columns="site_label",
                            values="price_pct", aggfunc="mean")
    pivot = pivot.loc[[s for s in pivot.index if s != "emergency"]]
    fig, ax = plt.subplots(figsize=figsize_mm(183, 70))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap=NPG_CMAP_SEQ,
                vmin=70, vmax=100, ax=ax,
                cbar_kws={"label": "价格 / 基准价 (%)", "shrink": 0.8},
                annot_kws={"size": 7}, linewidths=0.3, linecolor="white")
    ax.set_xlabel("情景 / 站点")
    ax.set_ylabel("服务")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(figdir() / "q4_pricing_heatmap.png")
    plt.close()


def main():
    plot_scenario_comparison()
    plot_pricing_heatmap()
    print("Q4 plots saved")


if __name__ == "__main__":
    main()
