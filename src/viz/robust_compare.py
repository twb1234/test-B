"""Q4 v3 鲁棒优化可视化：3 候选 × 8 角点的 KPI 分布盒须图 + min-max 决策。"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.viz.common import figsize_mm, NPG_COLORS, save_dual
from src.config import TABLES_DIR


CANDIDATE_CN = {
    "v2_baseline":   "v2 基准 (CGH)",
    "Q4_C_140wan":   "Q4 140 万 (AEGI)",
    "v3_DP_phased":  "v3 DP 分批",
}


def plot_robust(save_name: str = "q4_robust_compare"):
    df = pd.read_csv(TABLES_DIR / "q4_robust_scenarios.csv",
                      encoding="utf-8-sig")
    summary = pd.read_csv(TABLES_DIR / "q4_robust_summary.csv",
                           encoding="utf-8-sig")

    candidates = list(df["candidate"].unique())
    palette = [NPG_COLORS[i] for i in range(len(candidates))]

    fig = plt.figure(figsize=figsize_mm(220, 110))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.2],
                           left=0.06, right=0.97, top=0.84, bottom=0.20,
                           wspace=0.40)

    # ===== (a) 覆盖率分布 =====
    ax_a = fig.add_subplot(gs[0, 0])
    box_data_cov = [df[df["candidate"] == c]["coverage"].values
                    for c in candidates]
    bp_a = ax_a.boxplot(box_data_cov, patch_artist=True,
                         widths=0.5, showfliers=True,
                         boxprops=dict(linewidth=0.8),
                         medianprops=dict(color="#222", linewidth=1.4))
    for patch, color in zip(bp_a["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax_a.set_xticklabels([CANDIDATE_CN[c] for c in candidates],
                          fontsize=8.5, rotation=12)
    ax_a.set_ylabel("覆盖率", fontsize=9.5)
    ax_a.set_title("(a) 8 角点覆盖率分布",
                   fontsize=10.5, fontweight="bold", loc="left", pad=6)
    ax_a.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax_a.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_a.spines[spine].set_visible(False)

    # ===== (b) 满意度分布 =====
    ax_b = fig.add_subplot(gs[0, 1])
    box_data_sat = [df[df["candidate"] == c]["avg_sat"].values
                    for c in candidates]
    bp_b = ax_b.boxplot(box_data_sat, patch_artist=True,
                         widths=0.5, showfliers=True,
                         boxprops=dict(linewidth=0.8),
                         medianprops=dict(color="#222", linewidth=1.4))
    for patch, color in zip(bp_b["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax_b.set_xticklabels([CANDIDATE_CN[c] for c in candidates],
                          fontsize=8.5, rotation=12)
    ax_b.set_ylabel("平均满意度", fontsize=9.5)
    ax_b.set_title("(b) 8 角点满意度分布",
                   fontsize=10.5, fontweight="bold", loc="left", pad=6)
    ax_b.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax_b.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_b.spines[spine].set_visible(False)

    # ===== (c) 利润 worst-mean-best 棒糖图 =====
    ax_c = fig.add_subplot(gs[0, 2])
    x = np.arange(len(candidates))
    for k, c in enumerate(candidates):
        sub = summary[summary["candidate"] == c].iloc[0]
        worst = sub["profit_worst"]
        best = sub["profit_best"]
        mean = sub["profit_mean"]
        # 范围线
        ax_c.plot([k, k], [worst, best], "-", color=palette[k],
                   linewidth=2.5, alpha=0.6)
        # worst / best 端点
        ax_c.plot(k, worst, "v", color=palette[k], markersize=10,
                   markeredgecolor="white", markeredgewidth=0.8)
        ax_c.plot(k, best, "^", color=palette[k], markersize=10,
                   markeredgecolor="white", markeredgewidth=0.8)
        # mean 圆点
        ax_c.plot(k, mean, "o", color=palette[k], markersize=11,
                   markeredgecolor="black", markeredgewidth=0.8,
                   zorder=5)
        # 数值标注
        ax_c.text(k + 0.12, worst, f"worst {worst:.0f}",
                   va="center", fontsize=7, color="#222")
        ax_c.text(k + 0.12, best, f"best {best:.0f}",
                   va="center", fontsize=7, color="#222")
        ax_c.text(k + 0.12, mean, f"mean {mean:.0f}",
                   va="center", fontsize=7, fontweight="bold",
                   color=palette[k])

    ax_c.axhline(0, color="#666", linewidth=0.8,
                  linestyle="--", alpha=0.5)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([CANDIDATE_CN[c] for c in candidates],
                          fontsize=8.5, rotation=12)
    ax_c.set_ylabel("总利润 (元/年)", fontsize=9.5)
    ax_c.set_title("(c) 8 角点利润 worst-mean-best",
                   fontsize=10.5, fontweight="bold", loc="left", pad=6)
    ax_c.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax_c.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_c.spines[spine].set_visible(False)
    # 扩展 x 轴让数值标签有空间
    ax_c.set_xlim(-0.4, len(candidates) - 0.4)

    # min-max 标识
    best_idx = summary["profit_worst"].idxmax()
    best_cand = summary.iloc[best_idx]["candidate"]
    fig.text(0.5, 0.06,
              f"min-max 最优 = {CANDIDATE_CN[best_cand]} "
              f"(最差利润 {summary.iloc[best_idx]['profit_worst']:.0f} 元)",
              ha="center", fontsize=9.5, color="#E64B35",
              fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.3",
                        facecolor="#FFF5F0", edgecolor="#E64B35",
                        linewidth=0.8))

    fig.suptitle("Q4 v3 鲁棒优化：3 候选方案在 8 个不确定角点下的指标分布",
                 fontsize=11.5, fontweight="bold",
                 x=0.06, ha="left", y=0.96)

    save_dual(fig, save_name)
    plt.close(fig)
    print("Robust compare figure saved")


if __name__ == "__main__":
    plot_robust()
