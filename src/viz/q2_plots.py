"""Q2 可视化：选址地图、站点指标、小区满意度 — Nature 风格。"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import MDS
from src.viz.common import (figdir, figsize_mm, add_panel_labels,
                             SCALE_COLORS, NPG_COLORS)
from src.config import COMMUNITIES, SCALE_CN, TABLES_DIR

SCALE_SIZE = {"small": 350, "medium": 700, "large": 1300}


def plot_site_map(config, detail, distance_df):
    """单面板：MDS 投影下的选址，连线表示指派。"""
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42,
              normalized_stress="auto")
    coords = mds.fit_transform(distance_df.loc[COMMUNITIES, COMMUNITIES].values)

    fig, ax = plt.subplots(figsize=figsize_mm(160, 130))
    # 指派连线
    for c, site in detail["assign"].items():
        if site is None:
            continue
        i, j = COMMUNITIES.index(c), COMMUNITIES.index(site)
        ax.plot([coords[i, 0], coords[j, 0]],
                [coords[i, 1], coords[j, 1]],
                "-", color="gray", alpha=0.45, linewidth=0.7, zorder=1)
    # 小区/站点
    for i, c in enumerate(COMMUNITIES):
        scale = config[c]
        if scale is not None:
            ax.scatter(coords[i, 0], coords[i, 1], s=SCALE_SIZE[scale],
                       c=SCALE_COLORS[scale], edgecolors="black", linewidths=0.8,
                       zorder=3)
            ax.annotate(c, (coords[i, 0], coords[i, 1]),
                        fontsize=10, fontweight="bold", ha="center", va="center",
                        color="white", zorder=4)
        else:
            ax.scatter(coords[i, 0], coords[i, 1], s=180, c="#E8E8E8",
                       edgecolors="gray", linewidths=0.6, zorder=2)
            ax.annotate(c, (coords[i, 0], coords[i, 1]),
                        fontsize=9, ha="center", va="center", color="black",
                        zorder=4)
    ax.set_xlabel("MDS 维度 1"); ax.set_ylabel("MDS 维度 2")
    # 图例（手动构造，避免 scatter 大小不一致）
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SCALE_COLORS["small"],
               markeredgecolor="black", markersize=8, label="小型"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SCALE_COLORS["medium"],
               markeredgecolor="black", markersize=11, label="中型"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SCALE_COLORS["large"],
               markeredgecolor="black", markersize=14, label="大型"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#E8E8E8",
               markeredgecolor="gray", markersize=7, label="未建站"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
              title="规模")
    plt.tight_layout()
    plt.savefig(figdir() / "q2_site_map.png")
    plt.close()


def _draw_bullet(ax, val, tgt, color, *, show_target=True):
    """单个 bullet bar：灰色三段背景 + 彩色细实条 + 黑色目标线。"""
    ax.barh(0, tgt * 0.6, color="#EFEFEF", height=0.7, zorder=1)
    ax.barh(0, tgt * 0.2, left=tgt * 0.6, color="#DCDCDC",
            height=0.7, zorder=1)
    ax.barh(0, tgt * 0.2, left=tgt * 0.8, color="#C8C8C8",
            height=0.7, zorder=1)
    ax.barh(0, val, color=color, height=0.35, zorder=3,
            edgecolor="white", linewidth=0.5)
    if show_target:
        ax.axvline(tgt, color="#222", linewidth=1.0,
                   ymin=0.15, ymax=0.85, zorder=4)
    ax.set_xlim(0, max(tgt, val) * 1.05)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([]); ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _resolve_target(target_key, *, cap, elders_cap, profit_cap):
    return {
        "cap": cap, "elders_cap": elders_cap, "profit_cap": profit_cap,
    }.get(target_key, target_key)


def plot_station_metrics(stations_df: pd.DataFrame):
    """Bullet chart：每站点一行，4 个指标横向 bullet bar。

    设计：
    - 行 = 站点，列 = 指标
    - 每个 bullet：灰色三段背景 (60/80/100) + 彩色实际值条 + 黑色目标标记
    - 右上大字 KPI 值，右下浅灰单位
    - 左侧站点字母+规模
    """
    from src.viz.common import save_dual
    sites = stations_df["site"].tolist()
    n = len(sites)
    metrics = [
        ("利用率", "utilization", 1.0, "", lambda v: f"{v*100:.1f}%"),
        ("日有效服务", "daily_effective_visits", "cap", "人次/日",
         lambda v: f"{v:.0f}"),
        ("覆盖老人", "covered_elders", "elders_cap", "人",
         lambda v: f"{int(v):,}"),
        ("年利润", "annual_profit_yuan", "profit_cap", "万元",
         lambda v: f"{v/1e4:.1f}"),
    ]
    elders_cap = stations_df["covered_elders"].max() * 1.15
    profit_cap = stations_df["annual_profit_yuan"].max() * 1.15

    fig, axes = plt.subplots(n, len(metrics),
                              figsize=figsize_mm(180, 22 + 28 * n),
                              gridspec_kw={"hspace": 0.55, "wspace": 0.35})
    if n == 1:
        axes = np.array([axes])

    for i, site in enumerate(sites):
        row = stations_df.iloc[i]
        color = SCALE_COLORS[row["scale"]]

        for j, (title, col, target_key, unit, fmt) in enumerate(metrics):
            ax = axes[i, j]
            val = row[col]
            tgt = _resolve_target(target_key, cap=row["daily_cap"],
                                  elders_cap=elders_cap,
                                  profit_cap=profit_cap)
            show_tgt = target_key not in ("profit_cap",)
            _draw_bullet(ax, val, tgt, color, show_target=show_tgt)

            if i == 0:
                ax.set_title(title, fontsize=9, color="#333", pad=6,
                             fontweight="bold")
            if j == 0:
                ax.text(-0.08, 0.5, f"{site}\n{SCALE_CN[row['scale']]}",
                        transform=ax.transAxes, fontsize=10,
                        fontweight="bold", color=color,
                        ha="right", va="center", linespacing=1.4)
            ax.text(0.99, 0.85, fmt(val), transform=ax.transAxes,
                    fontsize=11, fontweight="bold", color="#222",
                    ha="right", va="top")
            if unit:
                ax.text(0.99, 0.15, unit, transform=ax.transAxes,
                        fontsize=6.5, color="#888",
                        ha="right", va="bottom")

    fig.suptitle("各服务站运营指标", fontsize=12,
                 fontweight="bold", x=0.04, ha="left", y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    save_dual(fig, "q2_station_metrics")
    plt.close()


def plot_pareto_front():
    """Q2 Pareto: 多预算 × 多 λ 散点 + 各预算下的「右上凸」前沿连线。"""
    df = pd.read_csv(TABLES_DIR / "q2_pareto_front.csv")
    fig, ax = plt.subplots(figsize=figsize_mm(140, 100))

    budgets = sorted(df["budget_wan"].unique())
    palette = [NPG_COLORS[i] for i in range(len(budgets))]
    for budget, color in zip(budgets, palette):
        sub = df[df["budget_wan"] == budget].copy()
        # 取每个预算下的 Pareto 前沿（dedupe by coverage, keep max sat）
        front = sub.groupby("coverage")["avg_sat"].max().reset_index()
        front = front.sort_values("coverage")
        ax.plot(front["coverage"] * 100, front["avg_sat"],
                "-o", color=color, linewidth=1.4, markersize=7,
                markeredgecolor="black", markeredgewidth=0.4,
                label=f"预算 {budget} 万")
        # 标 λ=0 和 λ=1 极值点
        for extreme_lam in [0.0, 1.0]:
            pt = sub[sub["lam"] == extreme_lam]
            if not pt.empty:
                p = pt.iloc[0]
                ax.annotate(f"λ={extreme_lam}",
                            (p["coverage"] * 100, p["avg_sat"]),
                            textcoords="offset points", xytext=(7, 4),
                            fontsize=6.5, color=color)

    ax.set_xlabel("覆盖率 (%)"); ax.set_ylabel("加权平均满意度")
    ax.set_title("Q2 Pareto 前沿（多预算 × λ 扫描）")
    ax.legend(loc="lower left", title="建设预算")
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(figdir() / "q2_pareto_front.png")
    plt.close()


def main():
    from src.data.loader import load_distance_matrix
    from src.q2_siting.optimizer import find_optimal
    best = find_optimal(120, verbose=False)
    plot_site_map(best["config"], best["detail"], load_distance_matrix())
    stations_df = pd.read_csv(TABLES_DIR / "q2_stations.csv")
    plot_station_metrics(stations_df)
    plot_pareto_front()
    print("Q2 plots saved")


if __name__ == "__main__":
    main()
