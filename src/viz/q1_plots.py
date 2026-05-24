"""Q1 可视化：人口走势、需求热力图 — Nature 风格。"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.viz.common import (figdir, figsize_mm, add_panel_labels,
                             ELDER_COLORS, NPG_CMAP_SEQ)
from src.config import COMMUNITIES, ELDER_CN, SERVICES_CN, ELDER_TYPES, SERVICES


def plot_population_trends(forecast: dict):
    """2×5 stackplot 网格：每小区一个面板，加 a–j 字母。"""
    fig, axes = plt.subplots(2, 5, figsize=figsize_mm(183, 100), sharey=False)
    colors = [ELDER_COLORS[t] for t in ELDER_TYPES]
    for ax, c in zip(axes.flat, COMMUNITIES):
        years = sorted(forecast.keys())
        s = [forecast[y].loc[c, "self_care"] for y in years]
        m = [forecast[y].loc[c, "semi_disabled"] for y in years]
        d = [forecast[y].loc[c, "disabled"] for y in years]
        ax.stackplot(years, s, m, d,
                     labels=[ELDER_CN[t] for t in ELDER_TYPES],
                     colors=colors, alpha=0.9)
        ax.set_title(f"小区 {c}", fontsize=9)
        ax.set_xlabel("年", fontsize=8)
        ax.set_ylabel("老人数", fontsize=8)
        ax.set_xticks(years)
    # 只在最后一个子图右上加图例（避免 10 个图都重复）
    axes.flat[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1),
                          fontsize=7)
    add_panel_labels(axes)
    plt.tight_layout()
    plt.savefig(figdir() / "q1_1_population_trends.png")
    plt.close()


def plot_disability_rate_trends(forecast: dict):
    """每小区失能比例 (D / 总老人) 的 5 年走势。

    比"总人数趋势"信息密度高得多——展示了实际的结构性老龄化压力。
    所有线必然向上（失能不可恢复+持续流入），但斜率与起点差异显著。
    """
    fig, ax = plt.subplots(figsize=figsize_mm(140, 85))
    years = sorted(forecast.keys())
    # 按 Y0 失能率排序，让图例顺序与最终值大致一致
    y0_rates = {c: forecast[0].loc[c, "disabled"]
                / forecast[0].loc[c].sum() for c in COMMUNITIES}
    order = sorted(COMMUNITIES, key=lambda c: -y0_rates[c])
    for idx, c in enumerate(order):
        rates = [forecast[y].loc[c, "disabled"] / forecast[y].loc[c].sum() * 100
                 for y in years]
        ax.plot(years, rates, marker="o", markersize=4, linewidth=1.4,
                label=c)
    ax.set_xlabel("年")
    ax.set_ylabel("失能老人占比 (%)")
    ax.set_title("各小区失能老人占比 5 年演化", fontsize=10)
    ax.set_xticks(years)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), ncol=1,
              title="小区")
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(figdir() / "q1_1_disability_rate.png")
    plt.close()


def plot_demand_heatmap(df: pd.DataFrame, title: str, fname: str):
    """单面板热力图：service × community → 月需求次数。"""
    pivot = df.pivot_table(index="service", columns="community",
                            values="demand_per_month", aggfunc="sum")
    pivot = pivot.reindex(SERVICES)
    pivot.index = [SERVICES_CN[s] for s in pivot.index]
    pivot = pivot[COMMUNITIES]
    fig, ax = plt.subplots(figsize=figsize_mm(160, 70))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap=NPG_CMAP_SEQ, ax=ax,
                cbar_kws={"label": "月需求次数", "shrink": 0.8, "aspect": 20},
                annot_kws={"size": 7}, linewidths=0.3, linecolor="white")
    ax.set_title(title, fontsize=10, pad=8)
    ax.set_xlabel("小区"); ax.set_ylabel("服务")
    plt.tight_layout()
    plt.savefig(figdir() / fname)
    plt.close()


def plot_demand_by_type(df: pd.DataFrame, fname: str = "q1_3_demand_by_type.png"):
    """堆叠柱：服务 × 老人类型 → 月需求总和。"""
    agg = df.groupby(["service", "elder_type"])["demand_per_month"].sum().unstack()
    agg = agg.reindex(SERVICES)[ELDER_TYPES]
    agg.index = [SERVICES_CN[s] for s in agg.index]
    agg.columns = [ELDER_CN[t] for t in agg.columns]
    colors = [ELDER_COLORS[t] for t in ELDER_TYPES]
    fig, ax = plt.subplots(figsize=figsize_mm(140, 80))
    agg.plot(kind="bar", stacked=True, ax=ax, color=colors,
             edgecolor="white", linewidth=0.4)
    ax.set_ylabel("月需求次数")
    ax.set_xlabel("服务")
    ax.legend(title="老人类型", loc="upper right")
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(figdir() / fname)
    plt.close()


def main():
    from src.data.loader import load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5
    from src.q1_prediction.demand_theoretical import theoretical_demand

    cb = load_community_basics()
    forecast = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    cd = constrained_demand_year5(forecast[5], cb["income_per_capita"])
    td = theoretical_demand(forecast[5])

    plot_population_trends(forecast)
    plot_disability_rate_trends(forecast)
    plot_demand_heatmap(td, "第 5 年末理论月需求次数（未约束）",
                        "q1_2_theoretical_heatmap.png")
    plot_demand_heatmap(cd, "第 5 年末约束后月需求次数",
                        "q1_3_constrained_heatmap.png")
    plot_demand_by_type(cd)
    print("Q1 plots saved")


if __name__ == "__main__":
    main()
