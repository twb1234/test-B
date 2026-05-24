"""Q3 可视化：定价对比、利润补贴、满意度分解 — Nature 风格。"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.viz.common import (figdir, figsize_mm, add_panel_labels, NPG_COLORS)
from src.config import (TABLES_DIR, BASE_PRICE, SERVICES, SERVICES_CN,
                        SAT_WEIGHTS)


def plot_pricing_dumbbell():
    """单面板 dumbbell：每个服务一根水平条，从基准价滑到最优价（3 站点合一）。

    比分组柱信息密度高——直接展示绝对降幅 + 折扣比例，避免 3 个几乎相同的柱子。
    """
    df = pd.read_csv(TABLES_DIR / "q3_pricing.csv")
    # 排除紧急救助（基准价 = 0）
    services_paid = [s for s in SERVICES if BASE_PRICE[s] > 0]
    # 各服务跨 3 站点的平均最优价
    opt_prices = {
        s: df[df["service"] == s]["optimal_price"].mean()
        for s in services_paid
    }
    base_prices = {s: BASE_PRICE[s] for s in services_paid}
    # 按基准价从大到小排序
    services_paid.sort(key=lambda s: -base_prices[s])

    fig, ax = plt.subplots(figsize=figsize_mm(160, 75))
    y_pos = np.arange(len(services_paid))
    for i, s in enumerate(services_paid):
        b, o = base_prices[s], opt_prices[s]
        # 连接线
        ax.plot([o, b], [i, i], "-", color="#BBBBBB",
                linewidth=4, solid_capstyle="round", zorder=1)
        # 基准价点（灰色）
        ax.scatter(b, i, s=140, color="#888888",
                   edgecolor="black", linewidth=0.6, zorder=3,
                   label="基准价" if i == 0 else None)
        # 最优价点（NPG 红）
        ax.scatter(o, i, s=140, color=NPG_COLORS[0],
                   edgecolor="black", linewidth=0.6, zorder=3,
                   label="最优价" if i == 0 else None)
        # 标注降幅 + 百分比
        drop = b - o
        pct = drop / b * 100
        ax.annotate(f"-¥{drop:.2f} ({pct:.1f}%)",
                    xy=((o + b) / 2, i), xytext=(0, 8),
                    textcoords="offset points",
                    ha="center", fontsize=7.5, color=NPG_COLORS[0])
        # 端点数值
        ax.text(o - 0.6, i, f"¥{o:.2f}", ha="right", va="center", fontsize=7.5)
        ax.text(b + 0.6, i, f"¥{b:.2f}", ha="left", va="center", fontsize=7.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([SERVICES_CN[s] for s in services_paid])
    ax.set_xlabel("价格 (元/次)")
    ax.set_title("Q3: 各服务基准价 → 最优价的让利幅度（3 站点均值）",
                  fontsize=10)
    ax.set_xlim(left=min(opt_prices.values()) - 3,
                right=max(base_prices.values()) + 5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(figdir() / "q3_pricing_dumbbell.png")
    plt.close()


def plot_profit_subsidy():
    """1×3 子图：a/b/c。"""
    df = pd.read_csv(TABLES_DIR / "q3_station_summary.csv")
    sites = df["site"].tolist()

    fig, axes = plt.subplots(1, 3, figsize=figsize_mm(183, 70))
    x = np.arange(len(sites))
    w = 0.35

    axes[0].bar(x - w / 2, df["service_profit"] / 1e4, w,
                 label="服务利润", color=NPG_COLORS[0],
                 edgecolor="black", linewidth=0.4)
    axes[0].bar(x + w / 2, df["subsidy_used"] / 1e4, w,
                 label="政府补贴", color=NPG_COLORS[1],
                 edgecolor="black", linewidth=0.4)
    axes[0].set_xticks(x); axes[0].set_xticklabels(sites)
    axes[0].set_title("服务利润 vs 补贴")
    axes[0].set_ylabel("万元/年")
    axes[0].legend()

    axes[1].bar(sites, df["profit_rate"] * 100, color=NPG_COLORS[3],
                 edgecolor="black", linewidth=0.4)
    axes[1].axhline(0, color="black", linewidth=0.5)
    axes[1].axhline(8, color="#E64B35", linestyle="--", linewidth=0.8,
                     label="8% 上限")
    axes[1].set_title("利润率")
    axes[1].set_ylabel("%")
    axes[1].legend()

    axes[2].bar(sites, df["annual_profit"] / 1e4, color=NPG_COLORS[2],
                 edgecolor="black", linewidth=0.4)
    axes[2].axhline(0, color="black", linewidth=0.5)
    axes[2].set_title("年度净利润")
    axes[2].set_ylabel("万元")

    for ax in axes:
        ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
        ax.set_axisbelow(True)
    add_panel_labels(axes)
    plt.tight_layout()
    plt.savefig(figdir() / "q3_profit_subsidy.png")
    plt.close()


def plot_satisfaction_breakdown():
    """单面板堆叠柱：S1/S2/S3 加权贡献。"""
    from src.q2_siting.optimizer import find_optimal
    from src.q2_siting.satisfaction import s1_distance, s2_response, s3_price
    from src.data.loader import load_distance_matrix
    from src.config import COMMUNITIES
    best = find_optimal(120, verbose=False)
    dm = load_distance_matrix()
    pricing = pd.read_csv(TABLES_DIR / "q3_pricing.csv")
    site_prices = {}
    for site in pricing["site"].unique():
        site_prices[site] = {row["service"]: row["optimal_price"]
                              for _, row in pricing[pricing["site"] == site].iterrows()}

    rows = []
    for c in COMMUNITIES:
        site = best["detail"]["assign"][c]
        if site is None:
            rows.append({"community": c, "S1_w": 0, "S2_w": 0, "S3_w": 0, "total": 0})
            continue
        s1 = s1_distance(dm.loc[c, site])
        s2 = s2_response(best["detail"]["utilization"][site])
        s3_vals = [s3_price(site_prices[site][svc], BASE_PRICE[svc]) for svc in SERVICES]
        s3 = sum(s3_vals) / len(s3_vals)
        total = (SAT_WEIGHTS["distance"] * s1
                 + SAT_WEIGHTS["response"] * s2
                 + SAT_WEIGHTS["price"] * s3)
        total = min(max(total, 0.6), 1.0)
        rows.append({"community": c,
                     "S1_w": SAT_WEIGHTS["distance"] * s1,
                     "S2_w": SAT_WEIGHTS["response"] * s2,
                     "S3_w": SAT_WEIGHTS["price"] * s3,
                     "total": total})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "q3_satisfaction_breakdown.csv",
              index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=figsize_mm(150, 80))
    ax.bar(df["community"], df["S1_w"], label="S1 距离 × 0.2",
           color=NPG_COLORS[1], edgecolor="white", linewidth=0.4)
    ax.bar(df["community"], df["S2_w"], bottom=df["S1_w"],
           label="S2 响应 × 0.3", color=NPG_COLORS[4],
           edgecolor="white", linewidth=0.4)
    ax.bar(df["community"], df["S3_w"],
           bottom=df["S1_w"] + df["S2_w"],
           label="S3 价格 × 0.5", color=NPG_COLORS[2],
           edgecolor="white", linewidth=0.4)
    ax.axhline(0.60, color="black", linestyle=":", linewidth=0.6,
                label="下限 0.60")
    ax.set_ylabel("满意度")
    ax.set_xlabel("小区")
    ax.legend(loc="upper right", ncol=2)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(figdir() / "q3_satisfaction_breakdown.png")
    plt.close()


def main():
    plot_pricing_dumbbell()
    plot_profit_subsidy()
    plot_satisfaction_breakdown()
    print("Q3 plots saved")


if __name__ == "__main__":
    main()
