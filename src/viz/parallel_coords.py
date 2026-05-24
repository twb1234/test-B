"""Q4 衍生：5 情景的 6 维平行坐标对比。"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.viz.common import (figdir, figsize_mm, save_dual, NPG_COLORS)
from src.config import TABLES_DIR


def plot_parallel_coordinates():
    df = pd.read_csv(TABLES_DIR / "q4_sensitivity_comparison.csv")
    dims = [
        ("n_sites", "站点数", lambda v: v),
        ("coverage", "覆盖率 (%)", lambda v: v * 100),
        ("avg_satisfaction", "满意度", lambda v: v),
        ("total_subsidy_yuan", "补贴 (万元)", lambda v: v / 1e4),
        ("total_profit_yuan", "利润 (元)", lambda v: v),
        ("avg_price_pct_of_base", "价格 (%)", lambda v: v),
    ]
    n_dim = len(dims)

    transformed = pd.DataFrame({
        label: df[col].apply(fn)
        for col, label, fn in dims
    })
    mins = transformed.min().values
    maxs = transformed.max().values
    span = np.where(maxs - mins > 0, maxs - mins, 1.0)
    norm = (transformed.values - mins) / span

    fig, ax = plt.subplots(figsize=figsize_mm(190, 100))
    x = np.arange(n_dim)
    for i, scen in enumerate(df["scenario"]):
        color = NPG_COLORS[i % len(NPG_COLORS)]
        ax.plot(x, norm[i], "-o", color=color, linewidth=1.8,
                markersize=7, markeredgecolor="black",
                markeredgewidth=0.4, label=scen, alpha=0.9)

    # 平行轴
    for i in range(n_dim):
        ax.axvline(i, color="#CCCCCC", linewidth=1.0, zorder=0)
        # 端点刻度
        ax.text(i, 1.07, f"{maxs[i]:.2g}", ha="center", fontsize=7.5,
                color="#666", fontweight="bold")
        ax.text(i, -0.07, f"{mins[i]:.2g}", ha="center", fontsize=7.5,
                color="#666", fontweight="bold")
        # 中位刻度
        mid = (mins[i] + maxs[i]) / 2
        ax.text(i - 0.05, 0.5, f"{mid:.2g}", ha="right", fontsize=6.5,
                color="#AAA", style="italic")
        ax.scatter(i, 0.5, s=20, color="#CCCCCC", zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels([d[1] for d in dims], fontsize=9, rotation=10)
    ax.set_ylim(-0.12, 1.18)
    ax.set_yticks([])
    for spine in ["left", "right", "top", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
              title="情景", ncol=1, fontsize=8,
              title_fontsize=9)
    ax.set_title("Q4 五情景 6 维平行坐标对比", fontsize=12,
                 fontweight="bold", pad=18)
    plt.tight_layout()
    save_dual(fig, "q4_parallel_coords")
    plt.close()


def main():
    plot_parallel_coordinates()
    print("F-4 Parallel Coords saved")


if __name__ == "__main__":
    main()
