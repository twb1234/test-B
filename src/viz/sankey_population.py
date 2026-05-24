"""Q1 衍生：5 年老人状态流转 Sankey 图。

每个节点 = (年, 状态) 的竖柱；每条流 = 三次贝塞尔多边形。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from src.viz.common import (figdir, figsize_mm, save_dual, ELDER_COLORS)


def _bezier_band(x0, y0_top, y0_bot, x1, y1_top, y1_bot, color,
                 alpha=0.35, n_pts=40):
    """三次贝塞尔流带（上下两条曲线 + 闭合多边形）。"""
    t = np.linspace(0, 1, n_pts)
    x_mid_a, x_mid_b = x0 + 0.5 * (x1 - x0), x0 + 0.5 * (x1 - x0)
    # 上边界
    top_x = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * x_mid_a \
        + 3 * (1 - t) * t ** 2 * x_mid_b + t ** 3 * x1
    top_y = (1 - t) ** 3 * y0_top + 3 * (1 - t) ** 2 * t * y0_top \
        + 3 * (1 - t) * t ** 2 * y1_top + t ** 3 * y1_top
    # 下边界
    bot_x = top_x[::-1]
    bot_y = (1 - t) ** 3 * y0_bot + 3 * (1 - t) ** 2 * t * y0_bot \
        + 3 * (1 - t) * t ** 2 * y1_bot + t ** 3 * y1_bot
    bot_y = bot_y[::-1]
    xs = np.concatenate([top_x, bot_x])
    ys = np.concatenate([top_y, bot_y])
    return Polygon(np.column_stack([xs, ys]), closed=True,
                   facecolor=color, edgecolor="none", alpha=alpha)


def plot_population_sankey(forecast: dict, transition: dict):
    """Y0..Y5 全区合计 Sankey。"""
    years = sorted(forecast.keys())
    states = ["self_care", "semi_disabled", "disabled"]
    state_labels_cn = {"self_care": "自理", "semi_disabled": "半失能",
                       "disabled": "失能"}
    n_years = len(years)

    totals = {y: forecast[y].sum(axis=0) for y in years}
    max_total = max(sum(totals[y][s] for s in states) for y in years)
    gap_v = max_total * 0.04  # 状态间垂直 gap (4% of max)

    fig, ax = plt.subplots(figsize=figsize_mm(190, 110))
    bar_w = 0.5
    x_positions = np.arange(n_years) * 4.0

    # 各节点 (year, state) 的 (top_y, bottom_y)
    node = {}
    for i, y in enumerate(years):
        running_top = 0.0
        for s in states:
            count = float(totals[y][s])
            running_bot = running_top - count
            node[(y, s)] = (running_top, running_bot)
            ax.fill_between(
                [x_positions[i] - bar_w / 2, x_positions[i] + bar_w / 2],
                running_bot, running_top,
                color=ELDER_COLORS[s], edgecolor="black",
                linewidth=0.5, zorder=3,
            )
            # 数值标签
            ax.text(x_positions[i], (running_top + running_bot) / 2,
                    f"{int(count):,}", ha="center", va="center",
                    fontsize=7.5,
                    color="white" if s == "disabled" else "black",
                    fontweight="bold", zorder=5)
            running_top = running_bot - gap_v
        # 年份标签
        ax.text(x_positions[i], gap_v * 2, f"Y{y}",
                ha="center", va="bottom", fontsize=11, fontweight="bold",
                color="#3C5488")

    # 绘流（按转移概率）
    mu = transition["death_rate"]
    alpha_p = transition["self_to_semi"]
    beta_p = transition["semi_to_disabled"]

    for i in range(n_years - 1):
        y_a, y_b = years[i], years[i + 1]
        x_a = x_positions[i] + bar_w / 2
        x_b = x_positions[i + 1] - bar_w / 2

        S_a = float(totals[y_a]["self_care"])
        M_a = float(totals[y_a]["semi_disabled"])
        D_a = float(totals[y_a]["disabled"])

        flows = [
            ("self_care",     "self_care",     S_a * (1 - mu - alpha_p)),
            ("self_care",     "semi_disabled", S_a * alpha_p),
            ("semi_disabled", "semi_disabled", M_a * (1 - mu - beta_p)),
            ("semi_disabled", "disabled",      M_a * beta_p),
            ("disabled",      "disabled",      D_a * (1 - mu)),
        ]

        out_cursor = {s: node[(y_a, s)][0] for s in states}
        in_cursor = {s: node[(y_b, s)][0] for s in states}

        for src, dst, vol in flows:
            y0_top = out_cursor[src]
            y0_bot = y0_top - vol
            y1_top = in_cursor[dst]
            y1_bot = y1_top - vol
            band = _bezier_band(x_a, y0_top, y0_bot, x_b, y1_top, y1_bot,
                                color=ELDER_COLORS[dst], alpha=0.32)
            ax.add_patch(band)
            out_cursor[src] = y0_bot
            in_cursor[dst] = y1_bot

    # 图例
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="s", color="w",
               markerfacecolor=ELDER_COLORS[s], markersize=12,
               label=state_labels_cn[s])
        for s in states
    ]
    ax.legend(handles=handles, loc="lower center",
              bbox_to_anchor=(0.5, -0.05), ncol=3,
              title="老人类型", frameon=False)
    ax.set_title("全区 60+ 老人 5 年状态流转（Sankey）",
                 fontsize=12, pad=15, fontweight="bold")
    ax.axis("off")
    ax.set_xlim(x_positions[0] - 1, x_positions[-1] + 1)
    ax.set_ylim(-max_total - gap_v * 4, gap_v * 6)
    plt.tight_layout()
    save_dual(fig, "q1_population_sankey")
    plt.close()


def main():
    from src.data.loader import load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.config import TRANSITION
    cb = load_community_basics()
    forecast = project_five_years(
        cb[["self_care", "semi_disabled", "disabled"]]
    )
    plot_population_sankey(forecast, TRANSITION)
    print("F-1 Sankey saved")


if __name__ == "__main__":
    main()
