"""Q1 升级：年龄分层人口结构金字塔图（Y0 vs Y5）。

设计：
- 双 panel：左 = Y0 初始，右 = Y5 预测
- 每个 panel：3 年龄层（60-69, 70-79, 80+）× 3 健康状态（S/M/D）的双向水平条形
- 颜色：S=蓝、M=橙、D=红（与全文一致）
- 左侧（向左）= 男 (实际数据未分性别，这里两侧都是同一群体的不同健康状态)
  → 改成：左 = 自理+半失能；右 = 失能 — 凸显"失能比例"
- 顶部 KPI strip：总数、失能率、年龄中位数
"""
import numpy as np
import matplotlib.pyplot as plt
from src.viz.common import figsize_mm, ELDER_COLORS, NPG_COLORS, save_dual
from src.config import COMMUNITIES


def _aggregate_to_age_health(state_y):
    """state_y: {community: 3x3 mat}, 返回 9-元字典 (age, health) -> 总数。"""
    out = {}
    for c in COMMUNITIES:
        mat = state_y[c]
        for a_idx, age in enumerate(["60-69", "70-79", "80+"]):
            for h_idx, health in enumerate(["self_care",
                                              "semi_disabled", "disabled"]):
                out[(age, health)] = out.get((age, health), 0) + mat[a_idx, h_idx]
    return out


def plot_age_pyramid(save_name: str = "q1_age_pyramid"):
    from src.q1_prediction.population_age import project_five_years_age
    from src.data.loader import load_community_basics

    cb = load_community_basics()
    init = cb[["self_care", "semi_disabled", "disabled"]]
    fc = project_five_years_age(init)

    ages = ["80+", "70-79", "60-69"]  # 自上而下显示年龄递减
    healths = ["self_care", "semi_disabled", "disabled"]
    cn_health = {"self_care": "自理", "semi_disabled": "半失能", "disabled": "失能"}

    fig = plt.figure(figsize=figsize_mm(200, 110))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], left=0.06, right=0.97,
                           top=0.83, bottom=0.13, wspace=0.25)

    panels = [(0, fc[0], "Y0 (基准年)"), (5, fc[5], "Y5 (预测末年)")]

    for k, (yr, state, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        agg = _aggregate_to_age_health(state)

        # 自理+半失能放左侧（负值），失能放右侧（正值）
        y_pos = np.arange(len(ages))
        for a_idx, age in enumerate(ages):
            # 左侧 — 自理 + 半失能（堆叠）
            s_val = agg[(age, "self_care")]
            m_val = agg[(age, "semi_disabled")]
            d_val = agg[(age, "disabled")]

            # 左：自理（最左）
            ax.barh(a_idx, -s_val, color=ELDER_COLORS["self_care"],
                     edgecolor="white", linewidth=0.8,
                     label=cn_health["self_care"] if a_idx == 0 else None)
            # 左：半失能（接续）
            ax.barh(a_idx, -m_val, left=-s_val,
                     color=ELDER_COLORS["semi_disabled"],
                     edgecolor="white", linewidth=0.8,
                     label=cn_health["semi_disabled"] if a_idx == 0 else None)
            # 右：失能
            ax.barh(a_idx, d_val,
                     color=ELDER_COLORS["disabled"],
                     edgecolor="white", linewidth=0.8,
                     label=cn_health["disabled"] if a_idx == 0 else None)

            # 数值标注
            ax.text(-s_val - m_val - 50, a_idx, f"{int(s_val + m_val)}",
                     ha="right", va="center", fontsize=8.5, color="#222")
            ax.text(d_val + 30, a_idx, f"{int(d_val)}",
                     ha="left", va="center", fontsize=8.5, color="#222",
                     fontweight="bold")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(ages, fontsize=10, fontweight="bold")
        ax.set_xlabel("人数 (左：自理+半失能｜右：失能)", fontsize=9.5)
        ax.axvline(0, color="#333", linewidth=0.8)
        ax.set_title(f"({chr(97+k)}) {title}",
                     fontsize=11, fontweight="bold", loc="left", pad=6)

        # 对称 X 轴
        all_vals = [sum(agg[(a, h)] for h in healths) for a in ages]
        all_left = [agg[(a, "self_care")] + agg[(a, "semi_disabled")] for a in ages]
        max_left = max(all_left)
        max_right = max(agg[(a, "disabled")] for a in ages)
        x_max = max(max_left, max_right) * 1.15
        ax.set_xlim(-x_max, x_max)
        # X 轴使用绝对值
        ticks = ax.get_xticks()
        ax.set_xticklabels([f"{int(abs(t))}" for t in ticks], fontsize=8)
        ax.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
        ax.set_axisbelow(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

        if k == 0:
            ax.legend(loc="lower right", fontsize=8.5, frameon=False,
                       ncol=1)

        # KPI strip
        total = sum(sum(agg[(a, h)] for h in healths) for a in ages)
        disabled_total = sum(agg[(a, "disabled")] for a in ages)
        old_total = sum(agg[("80+", h)] for h in healths)
        kpi_txt = (f"总数 {int(total):,}  ·  "
                   f"失能率 {disabled_total/total*100:.2f}%  ·  "
                   f"80+ 占比 {old_total/total*100:.2f}%")
        ax.text(0.5, 1.02, kpi_txt, transform=ax.transAxes,
                 ha="center", va="bottom", fontsize=8.5, color="#3C5488",
                 fontweight="bold")

    fig.suptitle("Q1 v3 年龄分层 Markov 预测：5 年人口结构演化金字塔",
                 fontsize=12, fontweight="bold",
                 x=0.06, ha="left", y=0.97)

    save_dual(fig, save_name)
    plt.close(fig)
    print("age pyramid figure saved")


if __name__ == "__main__":
    plot_age_pyramid()
