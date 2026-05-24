"""Logit 离散选择模型可视化：3 个 β 下的指派概率矩阵 + 利用率对比。"""
import numpy as np
import matplotlib.pyplot as plt
from src.viz.common import figsize_mm, NPG_COLORS, save_dual
from src.config import COMMUNITIES


def plot_logit_choice(save_name: str = "q2_logit_choice"):
    from src.data.loader import load_distance_matrix, load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5
    from src.q2_siting.assignment import daily_demand_per_community
    from src.q2_siting.logit_assignment import solve_assignment_logit

    dist = load_distance_matrix()
    cb = load_community_basics()
    fc = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    demand = constrained_demand_year5(fc[5], cb["income_per_capita"])
    daily = daily_demand_per_community(demand)

    config = {c: None for c in COMMUNITIES}
    config["C"] = "small"
    config["G"] = "large"
    config["H"] = "large"

    betas = [np.inf, 10.0, 2.0]
    labels = ["β → ∞ (argmax)", "β = 10 (高敏感)", "β = 2 (低敏感)"]
    results = [solve_assignment_logit(config, dist, daily, beta=b)
               for b in betas]

    # ===== 1 行 4 列：3 个概率矩阵 + 1 个利用率对比 =====
    fig = plt.figure(figsize=figsize_mm(220, 110))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.1],
                           left=0.05, right=0.97, top=0.84, bottom=0.14,
                           wspace=0.45)

    sites = ["C", "G", "H"]
    cmap = plt.cm.YlOrRd
    for k, (b, lbl, r) in enumerate(zip(betas, labels, results)):
        ax = fig.add_subplot(gs[0, k])
        M = r["choice_prob"].loc[COMMUNITIES, sites].values
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(sites)))
        ax.set_xticklabels(sites, fontsize=10, fontweight="bold")
        ax.set_yticks(range(len(COMMUNITIES)))
        ax.set_yticklabels(COMMUNITIES, fontsize=8.5)
        ax.set_title(f"({chr(97+k)}) {lbl}",
                     fontsize=10, fontweight="bold", loc="left", pad=6)
        # 数值标注
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if v >= 0.01:
                    color = "white" if v > 0.5 else "#222"
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=7, color=color)
        if k == 0:
            ax.set_ylabel("小区", fontsize=9.5)
        ax.set_xlabel("站点", fontsize=9.5)

    # 第 4 列：利用率柱状对比
    ax_u = fig.add_subplot(gs[0, 3])
    x = np.arange(len(sites))
    width = 0.25
    colors = [NPG_COLORS[i] for i in range(3)]
    for k, (lbl, r) in enumerate(zip(labels, results)):
        utils = [r["utilization"][s] for s in sites]
        bars = ax_u.bar(x + (k - 1) * width, utils, width,
                         color=colors[k], label=lbl.split(" ")[0] + " " + lbl.split(" ")[1],
                         edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax_u.text(b.get_x() + b.get_width()/2, h + 0.02,
                       f"{h:.2f}", ha="center", va="bottom",
                       fontsize=6.8, color=colors[k])

    ax_u.axhline(1.0, color="#666", linestyle="--", linewidth=0.8,
                  label="容量上限")
    ax_u.set_xticks(x)
    ax_u.set_xticklabels(sites, fontsize=10, fontweight="bold")
    ax_u.set_ylabel("利用率 ρ", fontsize=9.5)
    ax_u.set_xlabel("站点", fontsize=9.5)
    ax_u.legend(loc="upper left", fontsize=7, frameon=False,
                 ncol=1, handletextpad=0.5)
    ax_u.set_title("(d) β 对站点负载的影响",
                   fontsize=10, fontweight="bold", loc="left", pad=6)
    ax_u.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax_u.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_u.spines[spine].set_visible(False)

    # 公共 colorbar
    cbar_ax = fig.add_axes([0.05, 0.05, 0.65, 0.018])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("选择概率 $P_{c \\to i}$", fontsize=8.5, labelpad=2)
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle("Logit 离散选择模型：β 控制老人选择的随机性",
                 fontsize=11.5, fontweight="bold",
                 x=0.05, ha="left", y=0.96)

    save_dual(fig, save_name)
    plt.close(fig)
    print("Logit choice figure saved")


if __name__ == "__main__":
    plot_logit_choice()
