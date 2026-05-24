"""Q1 故事图：用 1 张主图讲清"5 年人口结构演化 + 失能率分化"。

取代以下 3 张零散图：
- q1_1_population_trends.png (10 个小区独立 stackplot，信息密度低)
- q1_1_disability_rate.png    (10 根细线难辨)
- q1_3_demand_by_type.png     (普通堆叠柱)

新设计：1×3 panel
  (a) Streamgraph：全区 3 类老人 6 年（Y0→Y5）总量演化，对称基线
  (b) Slope chart：每小区失能占比 Y0→Y5，按 Y5 排名着色
  (c) Lollipop + 增长率：Y5 vs Y0 服务需求，按服务类型分组
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from src.viz.common import (figdir, figsize_mm, ELDER_COLORS, NPG_COLORS,
                             save_dual, add_panel_label)
from src.config import (COMMUNITIES, ELDER_CN, ELDER_TYPES,
                         SERVICES, SERVICES_CN, TABLES_DIR)


def _streamgraph(ax, forecast):
    """对称基线 streamgraph。"""
    years = sorted(forecast.keys())
    totals = {t: np.array([forecast[y][t].sum() for y in years])
              for t in ELDER_TYPES}
    # 对称基线
    stack = np.vstack([totals[t] for t in ELDER_TYPES])
    base = -stack.sum(axis=0) / 2
    bottom = base.copy()
    for t in ELDER_TYPES:
        ax.fill_between(years, bottom, bottom + totals[t],
                        facecolor=ELDER_COLORS[t], alpha=0.92,
                        edgecolor="white", linewidth=0.8,
                        label=ELDER_CN[t])
        bottom += totals[t]

    # 在 Y0 和 Y5 标注各类总数（K 格式）
    def _fmt(v):
        return f"{v/1000:.1f}k" if v >= 1000 else f"{int(v)}"
    for label_y in [years[0], years[-1]]:
        idx = years.index(label_y)
        cur = -stack[:, idx].sum() / 2
        for t in ELDER_TYPES:
            seg = totals[t][idx]
            ax.text(label_y, cur + seg / 2, _fmt(seg),
                    ha="center", va="center", fontsize=7.2,
                    color="white", fontweight="bold")
            cur += seg

    # 增长率注释（整数化）
    total_y0 = int(round(sum(totals[t][0] for t in ELDER_TYPES)))
    total_y5 = int(round(sum(totals[t][-1] for t in ELDER_TYPES)))
    growth = (total_y5 / total_y0 - 1) * 100
    ax.annotate(
        f"5 年总量 +{growth:.1f}%\n{total_y0:,} → {total_y5:,} 人",
        xy=(years[-1], stack[:, -1].sum() / 2),
        xytext=(years[0] + 0.3, stack[:, -1].sum() / 2 + 1500),
        fontsize=7.2, color="#3C5488",
        bbox=dict(boxstyle="round,pad=0.4,rounding_size=0.25",
                  facecolor="#F0F4FA", edgecolor="#3C5488",
                  linewidth=0.6),
        arrowprops=dict(arrowstyle="->", color="#3C5488", lw=0.6),
    )

    ax.set_xticks(years)
    ax.set_xlabel("年份")
    ax.set_ylabel("人数（对称基线）")
    ax.set_yticks([])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28),
              ncol=3, frameon=False, fontsize=8)
    ax.spines["left"].set_visible(False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def _slope_chart(ax, forecast):
    """每小区失能占比 Y0→Y5 slope，颜色 = Y5 排名（红=高，蓝=低）。"""
    years = sorted(forecast.keys())
    y0, y5 = years[0], years[-1]
    rates = pd.DataFrame({
        "y0": [forecast[y0].loc[c, "disabled"]
               / forecast[y0].loc[c].sum() * 100 for c in COMMUNITIES],
        "y5": [forecast[y5].loc[c, "disabled"]
               / forecast[y5].loc[c].sum() * 100 for c in COMMUNITIES],
    }, index=COMMUNITIES).sort_values("y5", ascending=False)

    # 颜色映射：Y5 高 → 红，Y5 低 → 蓝
    cmap = plt.cm.RdYlBu_r
    n = len(rates)
    for rank, (c, row) in enumerate(rates.iterrows()):
        color = cmap(rank / (n - 1))
        ax.plot([0, 1], [row["y0"], row["y5"]], "-o",
                color=color, markersize=4.5, linewidth=1.5,
                markeredgecolor="white", markeredgewidth=0.6,
                zorder=3)
        # 左标签
        ax.text(-0.04, row["y0"], c, fontsize=7.5,
                ha="right", va="center", color=color, fontweight="bold")
        # 右标签 + 数值
        ax.text(1.04, row["y5"], f"{c}  {row['y5']:.1f}%",
                fontsize=7.5, ha="left", va="center",
                color=color, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Y{y0}", f"Y{y5}"])
    ax.set_xlim(-0.18, 1.28)
    ax.set_ylabel("失能老人占比 (%)")
    for spine in ["top", "right", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)


def _lollipop_demand(ax, demand_df):
    """Lollipop：第 5 年末 6 项服务总需求 (千次/月)，按降序。"""
    agg = demand_df.groupby("service")["demand_per_month"].sum() / 1000
    agg = agg.reindex(SERVICES).sort_values()  # 升序，水平 lollipop 自下而上
    y_pos = np.arange(len(agg))
    colors = [NPG_COLORS[i % len(NPG_COLORS)] for i in range(len(agg))]
    for i, (svc, val) in enumerate(agg.items()):
        ax.plot([0, val], [i, i], color=colors[i],
                linewidth=2.2, solid_capstyle="round", zorder=2)
        ax.plot(val, i, "o", color=colors[i], markersize=10,
                markeredgecolor="white", markeredgewidth=1.2, zorder=3)
        ax.text(val + max(agg) * 0.025, i, f"{val:.1f}k",
                fontsize=8, va="center", color=colors[i],
                fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([SERVICES_CN[s] for s in agg.index], fontsize=8)
    ax.set_xlabel("月需求次数（千次）")
    ax.set_xlim(0, max(agg) * 1.18)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def plot_demographic_story():
    """1×3 故事图。"""
    from src.data.loader import load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5

    cb = load_community_basics()
    forecast = project_five_years(
        cb[["self_care", "semi_disabled", "disabled"]])
    demand = constrained_demand_year5(forecast[5], cb["income_per_capita"])

    fig = plt.figure(figsize=figsize_mm(200, 95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.1, 1.0],
                           left=0.05, right=0.97, top=0.86, bottom=0.18,
                           wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    _streamgraph(ax_a, forecast)
    _slope_chart(ax_b, forecast)
    _lollipop_demand(ax_c, demand)

    ax_a.set_title("(a) 5 年人口结构演化", fontsize=9.5,
                   fontweight="bold", loc="left", pad=8, color="#222")
    ax_b.set_title("(b) 各小区失能占比 Y0→Y5", fontsize=9.5,
                   fontweight="bold", loc="left", pad=8, color="#222")
    ax_c.set_title("(c) Y5 月需求 (按服务)", fontsize=9.5,
                   fontweight="bold", loc="left", pad=8, color="#222")

    fig.suptitle("人口转移与服务需求：5 年演化全景",
                 fontsize=12, fontweight="bold",
                 x=0.05, ha="left", y=0.97)

    save_dual(fig, "q1_demographic_story")
    plt.close(fig)
    print("demographic story figure saved")


def main():
    plot_demographic_story()


if __name__ == "__main__":
    main()
