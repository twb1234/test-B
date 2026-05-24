"""Q2 主图：hub-spoke 选址中心图。

设计：
- MDS 把 10x10 距离矩阵投影到 2D
- 站点：大号圆，规模配色，节点内嵌 KPI（覆盖人数/利用率）
- 服务光晕：每个站点叠加 3 圈 alpha 渐变，模拟服务半径辐射
- 指派边：贝塞尔曲线，线宽 ∝ 覆盖老人数，颜色 ∝ 满意度
- 未覆盖：灰色小圆 + 虚线圈
- 顶部 KPI 条 + 底部图例
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from sklearn.manifold import MDS

from src.viz.common import (figdir, figsize_mm, NPG_COLORS, SCALE_COLORS,
                             save_dual)
from src.config import COMMUNITIES, SCALE_CN, TABLES_DIR

SCALE_RADIUS = {"small": 0.35, "medium": 0.45, "large": 0.58}
HALO_LEVELS = 5

# 每个站点 callout 的偏移方向（手动微调，避免互相遮挡）
CALLOUT_OFFSET = {
    "C": (-0.9, -0.5),
    "G": (1.1, 0.0),
    "H": (1.1, 0.0),
}

SAT_CMAP = LinearSegmentedColormap.from_list(
    "sat_div",
    ["#E64B35", "#F39B7F", "#FFE08A", "#91D1C2", "#00A087"],
)


def _curved_edge(ax, p0, p1, *, lw, color, alpha):
    """从 p0 到 p1 画一条带轻微弧度的贝塞尔曲线。"""
    arrow = FancyArrowPatch(
        p0, p1,
        arrowstyle="-",
        connectionstyle="arc3,rad=0.15",
        linewidth=lw, color=color, alpha=alpha, zorder=2,
        capstyle="round",
    )
    ax.add_patch(arrow)


def _draw_halo(ax, x, y, base_radius, base_color, levels=HALO_LEVELS):
    """绘制径向 alpha 渐变服务光晕。"""
    for k in range(levels, 0, -1):
        r = base_radius * (1 + 0.65 * k / levels)
        alpha = 0.06 + 0.02 * (levels - k)
        ax.add_patch(Circle((x, y), r, facecolor=base_color,
                            edgecolor="none", alpha=alpha, zorder=1))


def _node_kpi_text(scale_cn, n_elders, util):
    """节点内嵌的两行文本。"""
    return f"{scale_cn}\n{int(n_elders)}人 · {util*100:.0f}%"


def plot_hub_spoke(config, detail, distance_df, stations_df, summary_df,
                   save_name="q2_hub_spoke"):
    """Q2 选址中心图。

    参数
    ----
    config: {community: scale_or_None}
    detail: {'assign': {community: site_or_None}, ...}
    distance_df: 10x10
    stations_df: q2_stations.csv 读出
    summary_df: q2_summary.csv 读出（取第一行）
    """
    # ---- MDS ----
    mds = MDS(n_components=2, dissimilarity="precomputed",
              random_state=42, normalized_stress="auto")
    coords = mds.fit_transform(distance_df.loc[COMMUNITIES, COMMUNITIES].values)
    # 归一到 ~[-2, 2]
    coords = (coords - coords.mean(0)) / coords.std(0) * 1.5
    pos = {c: tuple(coords[i]) for i, c in enumerate(COMMUNITIES)}

    # ---- 数据准备 ----
    assign_df = pd.read_csv(TABLES_DIR / "q2_assignment.csv", encoding="utf-8-sig")
    sat_map = dict(zip(assign_df["community"], assign_df["satisfaction"]))

    station_info = stations_df.set_index("site")
    site_set = set(stations_df["site"])

    # ---- Figure ----
    fig = plt.figure(figsize=figsize_mm(200, 180))
    # 标题
    fig.suptitle("社区养老服务站选址：hub-spoke 网络",
                 fontsize=13, fontweight="bold", x=0.04, ha="left", y=0.985)
    gs = fig.add_gridspec(
        nrows=22, ncols=20, left=0.03, right=0.98,
        top=0.93, bottom=0.03, hspace=0.0, wspace=0.0,
    )
    # 顶部 KPI strip
    ax_kpi = fig.add_subplot(gs[0:3, :])
    # 主图
    ax = fig.add_subplot(gs[3:21, :])
    # 底部图例
    ax_leg = fig.add_subplot(gs[21, :])

    # ========== 顶部 KPI strip ==========
    ax_kpi.axis("off")
    s = summary_df.iloc[0]
    kpis = [
        ("站点数", f"{int(s['n_stations'])}", "#3C5488"),
        ("总建设投入", f"{s['total_cost_wan']:.0f} 万", "#4DBBD5"),
        ("服务覆盖率", f"{s['coverage']*100:.2f}%", "#00A087"),
        ("平均满意度", f"{s['avg_satisfaction']:.3f}", "#E64B35"),
        ("综合评分", f"{s['score']:.3f}", "#F39B7F"),
    ]
    n = len(kpis)
    for i, (lbl, val, col) in enumerate(kpis):
        x = (i + 0.5) / n
        ax_kpi.text(x, 0.82, val, fontsize=15, fontweight="bold",
                    color=col, ha="center", va="center",
                    transform=ax_kpi.transAxes)
        ax_kpi.text(x, 0.18, lbl, fontsize=8, color="#666",
                    ha="center", va="center",
                    transform=ax_kpi.transAxes)

    # ========== 主图：halos ==========
    for site in site_set:
        scale = config[site]
        x, y = pos[site]
        _draw_halo(ax, x, y, SCALE_RADIUS[scale], SCALE_COLORS[scale])

    # ========== 指派边：曲线 ==========
    # 线宽 ∝ 该小区老人数（这里用满意度作为颜色权重）
    elder_counts = {c: int(detail.get("community_elders", {}).get(c, 1000))
                    for c in COMMUNITIES}
    # 退路：均匀线宽
    max_elder = max(elder_counts.values()) if elder_counts else 1
    for c, site in detail["assign"].items():
        if site is None or c == site:
            continue
        sat = sat_map.get(c, 0.8)
        sat_norm = (sat - 0.6) / 0.4
        color = SAT_CMAP(sat_norm)
        n_elder = elder_counts.get(c, 1000)
        lw = 1.0 + 3.5 * n_elder / max_elder
        _curved_edge(ax, pos[c], pos[site], lw=lw, color=color, alpha=0.78)

    # ========== 节点 ==========
    for c in COMMUNITIES:
        x, y = pos[c]
        if c in site_set:
            scale = config[c]
            r = SCALE_RADIUS[scale]
            # 阴影
            ax.add_patch(Circle((x - 0.02, y - 0.04), r * 1.02,
                                facecolor="black", edgecolor="none",
                                alpha=0.18, zorder=3))
            # 主体
            ax.add_patch(Circle((x, y), r, facecolor=SCALE_COLORS[scale],
                                edgecolor="white", linewidth=1.8, zorder=4))
            # 站点字母（居中、大号）
            ax.text(x, y, c, ha="center", va="center",
                    fontsize=int(20 * r / 0.58), fontweight="bold",
                    color="white", zorder=5)
        else:
            # 未建站小区
            ax.add_patch(Circle((x, y), 0.2, facecolor="white",
                                edgecolor="#888", linewidth=0.9,
                                linestyle=(0, (3, 2)), zorder=3))
            ax.text(x, y, c, ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color="#555", zorder=4)

    # ========== 站点 KPI 卡片（外部 callout）==========
    for site in site_set:
        x, y = pos[site]
        scale = config[site]
        r = SCALE_RADIUS[scale]
        info = station_info.loc[site]

        # 偏移方向（默认右上）
        dx, dy = CALLOUT_OFFSET.get(site, (r + 0.3, r + 0.3))

        # 多行 KPI 文本（标题行用 ▍前缀强化）
        lines = [
            f"▍{SCALE_CN[scale]} ({site})",
            f"覆盖  {int(info['covered_elders'])} 人",
            f"利用率  {info['utilization']*100:.1f}%",
            f"年利润  {info['annual_profit_yuan']/1e4:.1f} 万",
        ]
        ha = "left" if dx > 0 else "right"
        ax.annotate(
            "\n".join(lines), xy=(x, y),
            xytext=(x + dx, y + dy),
            fontsize=7.2, color="#222", ha=ha, va="center",
            linespacing=1.55,
            bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.3",
                      facecolor="white", edgecolor=SCALE_COLORS[scale],
                      linewidth=1.0, alpha=0.96),
            arrowprops=dict(arrowstyle="-", color=SCALE_COLORS[scale],
                            lw=0.8, alpha=0.75,
                            connectionstyle="arc3,rad=0.0"),
            zorder=6,
        )

    # 坐标轴
    ax.set_xlim(coords[:, 0].min() - 1.2, coords[:, 0].max() + 1.2)
    ax.set_ylim(coords[:, 1].min() - 1.2, coords[:, 1].max() + 1.2)
    ax.set_aspect("equal")
    ax.axis("off")

    # ========== 底部图例 ==========
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=SCALE_COLORS["small"],
               markeredgecolor="white", markersize=9, label="小型站 (≤1000人次/日)"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=SCALE_COLORS["medium"],
               markeredgecolor="white", markersize=12, label="中型站 (≤2000)"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=SCALE_COLORS["large"],
               markeredgecolor="white", markersize=14, label="大型站 (≤3000)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
               markeredgecolor="#888", markersize=7,
               linestyle="--", label="未建站小区（被指派）"),
        Line2D([0], [0], color=SAT_CMAP(0.95), lw=2.5,
               label="高满意度连接"),
        Line2D([0], [0], color=SAT_CMAP(0.2), lw=2.5,
               label="低满意度连接"),
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=6, frameon=False,
                  fontsize=7.5, handletextpad=0.5, columnspacing=1.2)

    save_dual(fig, save_name)
    plt.close(fig)


def main():
    from src.data.loader import load_distance_matrix, load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.q2_siting.optimizer import find_optimal

    cb = load_community_basics()
    forecast = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    elders_y5 = forecast[5].sum(axis=1).to_dict()

    best = find_optimal(120, verbose=False)
    # 注入 community_elders 给绘图函数
    best["detail"]["community_elders"] = elders_y5

    stations_df = pd.read_csv(TABLES_DIR / "q2_stations.csv",
                              encoding="utf-8-sig")
    summary_df = pd.read_csv(TABLES_DIR / "q2_summary.csv",
                             encoding="utf-8-sig")
    plot_hub_spoke(best["config"], best["detail"],
                   load_distance_matrix(), stations_df, summary_df)
    print("hub-spoke map saved")


if __name__ == "__main__":
    main()
