"""Q3 衍生：各站点年度财务瀑布分解。"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.viz.common import (figdir, figsize_mm, save_dual, NPG_COLORS,
                            add_panel_labels)
from src.config import (TABLES_DIR, SCALES, DEPRECIATION_YEARS,
                        DIRECT_COST, SERVICES)


def _waterfall_one(ax, site, scale, pricing_df, summary_row):
    """单个站点的瀑布图。"""
    df_site = pricing_df[pricing_df["site"] == site]
    revenue = float((df_site["optimal_price"] * df_site["annual_visits"]).sum())
    direct_cost = float(sum(
        DIRECT_COST[svc] *
        df_site[df_site["service"] == svc]["annual_visits"].sum()
        for svc in SERVICES
    ))
    fixed = SCALES[scale]["daily_fixed"] * 365
    depreciation = SCALES[scale]["build_wan"] * 10000 / DEPRECIATION_YEARS
    subsidy = float(summary_row["subsidy_used"])

    items = [
        ("营收", revenue, NPG_COLORS[2]),         # green
        ("直接\n成本", -direct_cost, NPG_COLORS[0]),  # red
        ("固定\n运营", -fixed, NPG_COLORS[0]),
        ("折旧", -depreciation, NPG_COLORS[0]),
        ("补贴", subsidy, NPG_COLORS[1]),         # blue
    ]
    # 累积净值
    cumulative = 0
    bottoms, heights, colors, labels = [], [], [], []
    for name, val, c in items:
        bottoms.append(cumulative + min(val, 0))
        heights.append(abs(val))
        colors.append(c)
        labels.append(name)
        cumulative += val

    # 净利润柱
    labels.append("净\n利润")
    bottoms.append(0)
    heights.append(cumulative)
    colors.append(NPG_COLORS[3] if cumulative >= 0 else NPG_COLORS[7])

    x = np.arange(len(items) + 1)
    bars = ax.bar(x, heights, bottom=bottoms, color=colors,
                  edgecolor="black", linewidth=0.5)

    # 连接虚线
    cum = 0
    for i in range(len(items)):
        cum += items[i][1]
        ax.plot([x[i] + 0.4, x[i + 1] - 0.4], [cum, cum],
                "--", color="gray", linewidth=0.6, alpha=0.7)

    # 数值标签（万元）— 旋转 90°放 bar 中心
    for i, (name, val, _) in enumerate(items):
        mid = bottoms[i] + heights[i] / 2
        ax.text(x[i], mid, f"{val/1e4:+.1f}万",
                ha="center", va="center", fontsize=8,
                color="white", fontweight="bold", rotation=90)
    # 净利润标签放 bar 旁
    net_mid = heights[-1] / 2
    ax.text(x[-1], net_mid, f"{cumulative/1e4:+.2f}万",
            ha="center", va="center", fontsize=8,
            color="white", fontweight="bold", rotation=90)
    ax.text(x[-1], heights[-1] + revenue * 0.04,
            "净利润", ha="center", fontsize=8.5, fontweight="bold",
            color=NPG_COLORS[3] if cumulative >= 0 else NPG_COLORS[7])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_title(f"站点 {site} ({scale})", fontsize=10, fontweight="bold")
    ax.set_ylabel("万元/年" if site == "C" else "")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    # 把 y 轴改为万元
    yticks = ax.get_yticks()
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y/1e4:.0f}" for y in yticks], fontsize=7.5)


def plot_profit_waterfall():
    pricing = pd.read_csv(TABLES_DIR / "q3_pricing.csv")
    summary = pd.read_csv(TABLES_DIR / "q3_station_summary.csv")
    sites = summary["site"].tolist()

    fig, axes = plt.subplots(1, len(sites), figsize=figsize_mm(190, 95),
                              sharey=False)
    if len(sites) == 1:
        axes = [axes]

    for ax, (_, row) in zip(axes, summary.iterrows()):
        _waterfall_one(ax, row["site"], row["scale"], pricing, row)

    add_panel_labels(axes, x=-0.18, y=1.06)
    fig.suptitle("各站点年度利润瀑布分解", fontsize=12, fontweight="bold",
                 y=1.02)
    plt.tight_layout()
    save_dual(fig, "q3_profit_waterfall")
    plt.close()


def main():
    plot_profit_waterfall()
    print("F-3 Waterfall saved")


if __name__ == "__main__":
    main()
