"""Q4 衍生：tornado 图。

3 个度量并列的水平 tornado：
- d_coverage (覆盖率敏感度)
- d_sat (满意度敏感度)
- d_profit (利润敏感度)

每行 = 一个参数，每行的左条 = 该参数最不利扰动方向，右条 = 最有利方向。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.viz.common import (figdir, figsize_mm, NPG_COLORS, save_dual)
from src.config import TABLES_DIR


METRIC_SPECS = [
    ("d_coverage", "覆盖率 Δ", lambda v: f"{v*100:+.2f}pp"),
    ("d_sat", "满意度 Δ", lambda v: f"{v:+.3f}"),
    ("d_profit", "利润 Δ (千元)", lambda v: f"{v:+.1f}k"),
]


def _summarize_param(group_df, metric):
    """单参数 group → (low, high, low_label, high_label)。"""
    vals = group_df[[metric, "delta"]].values
    low_idx = np.argmin(vals[:, 0])
    high_idx = np.argmax(vals[:, 0])
    low = vals[low_idx, 0]
    high = vals[high_idx, 0]
    return low, high, vals[low_idx, 1], vals[high_idx, 1]


def _draw_tornado_panel(ax, df, metric, title, fmt, color_map):
    """单 panel tornado：每参数一行，左右双向 bar。"""
    params = list(df["param"].unique())
    summaries = {}
    ranges = {}
    for p in params:
        sub = df[df["param"] == p]
        low, high, low_lbl, high_lbl = _summarize_param(sub, metric)
        summaries[p] = (low, high, low_lbl, high_lbl)
        ranges[p] = abs(high - low)
    params = sorted(params, key=lambda p: ranges[p])

    # 阈值：abs 值 < range_max × 0.05 视为"零波动"，仅显示一条灰短线
    range_max = max(ranges.values()) if ranges else 1.0
    eps = range_max * 0.05

    for i, p in enumerate(params):
        low, high, low_lbl, high_lbl = summaries[p]
        c = color_map[p]
        rng = abs(high - low)

        # 极小波动：用一根短灰线 + 单一标签替代两个互相重叠的 bar
        if rng < eps:
            ax.plot([low - eps * 0.5, high + eps * 0.5], [i, i],
                    "-", color="#BBB", linewidth=2.2)
            ax.text(0, i + 0.32, f"≈ 0  ({low_lbl}/{high_lbl})",
                    fontsize=6.5, ha="center", va="bottom",
                    color="#888", style="italic")
            continue

        if low < 0:
            ax.barh(i, low, color=c, alpha=0.85, height=0.6,
                    edgecolor="white", linewidth=0.5)
        if high > 0:
            ax.barh(i, high, color=c, alpha=0.85, height=0.6,
                    edgecolor="white", linewidth=0.5)
        if low > 0:
            ax.barh(i, low, color=c, alpha=0.85, height=0.6,
                    edgecolor="white", linewidth=0.5)
        if high < 0:
            ax.barh(i, high, color=c, alpha=0.85, height=0.6,
                    edgecolor="white", linewidth=0.5)

        # 值标签：放 bar 外端；扰动标识放 bar 内端的另一行
        if low != 0 and abs(low) > eps * 0.3:
            ax.text(low, i, f"  {fmt(low)}  ",
                    fontsize=7.2, ha="right" if low < 0 else "left",
                    va="center", color=c, fontweight="bold")
            ax.text(low * 0.5, i - 0.18, f"({low_lbl})",
                    fontsize=6, ha="center", va="center",
                    color="white", alpha=0.9)
        if high != 0 and high != low and abs(high) > eps * 0.3:
            ax.text(high, i, f"  {fmt(high)}  ",
                    fontsize=7.2, ha="left" if high > 0 else "right",
                    va="center", color=c, fontweight="bold")
            ax.text(high * 0.5, i + 0.18, f"({high_lbl})",
                    fontsize=6, ha="center", va="center",
                    color="white", alpha=0.9)

    ax.axvline(0, color="#333", linewidth=1.0, zorder=5)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels(params, fontsize=9, fontweight="bold")
    ax.set_ylim(-0.5, len(params) - 0.5)
    ax.set_title(title, fontsize=10, fontweight="bold",
                 loc="left", pad=6, color="#222")
    ax.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    xlim = ax.get_xlim()
    span = xlim[1] - xlim[0]
    ax.set_xlim(xlim[0] - span * 0.18, xlim[1] + span * 0.18)


def plot_tornado(save_name="q4_tornado"):
    full = pd.read_csv(TABLES_DIR / "q4_tornado.csv", encoding="utf-8-sig")
    df = full[full["param"] != "baseline"].copy()
    base = full[full["param"] == "baseline"].iloc[0]

    params = list(df["param"].unique())
    color_map = {p: NPG_COLORS[i % len(NPG_COLORS)]
                 for i, p in enumerate(params)}

    fig, axes = plt.subplots(
        3, 1, figsize=figsize_mm(180, 165),
        gridspec_kw={"hspace": 0.6},
    )
    for ax, (metric, title, fmt) in zip(axes, METRIC_SPECS):
        _draw_tornado_panel(ax, df, metric, title, fmt, color_map)

    fig.suptitle(
        f"参数敏感度 Tornado     baseline: "
        f"覆盖 {base['coverage']*100:.2f}%  ·  "
        f"满意度 {base['avg_sat']:.3f}  ·  "
        f"利润 {base['total_profit']:.1f}k",
        fontsize=11, fontweight="bold", x=0.04, ha="left", y=0.985,
    )
    save_dual(fig, save_name)
    plt.close(fig)
    print("tornado figure saved")


def main():
    plot_tornado()


if __name__ == "__main__":
    main()
