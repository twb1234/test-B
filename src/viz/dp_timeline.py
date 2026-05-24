"""Q2 v3 多阶段 DP 可视化：决策时间轴 + 累计现金流对比。"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src.viz.common import figsize_mm, NPG_COLORS, SCALE_COLORS, save_dual
from src.config import TABLES_DIR


SIZE_COLORS = {
    "none": "#E8E8E8",
    "small": SCALE_COLORS["small"],
    "medium": SCALE_COLORS["medium"],
    "large": SCALE_COLORS["large"],
}
SIZE_CN = {"none": "未建", "small": "小", "medium": "中", "large": "大"}


def plot_dp_timeline(save_name: str = "q2_dp_timeline"):
    path_df = pd.read_csv(TABLES_DIR / "q2_dp_optimal_path.csv",
                           encoding="utf-8-sig")
    cash_df = pd.read_csv(TABLES_DIR / "q2_dp_cashflow.csv",
                           encoding="utf-8-sig")

    fig = plt.figure(figsize=figsize_mm(200, 105))
    gs = fig.add_gridspec(2, 2,
                           height_ratios=[1, 1.1],
                           width_ratios=[1, 1.05],
                           left=0.07, right=0.97, top=0.88, bottom=0.10,
                           wspace=0.25, hspace=0.45)

    # ===== (a) DP 阶梯轨迹 =====
    ax_a = fig.add_subplot(gs[0, 0])
    sites = ["C", "G", "H"]
    years = sorted(path_df["year"].unique())

    for i, site in enumerate(sites):
        sub = path_df[path_df["site"] == site].sort_values("year")
        for _, row in sub.iterrows():
            y_pos = len(sites) - 1 - i
            ax_a.add_patch(Rectangle(
                (row["year"] - 0.45, y_pos - 0.35), 0.9, 0.7,
                facecolor=SIZE_COLORS[row["size"]],
                edgecolor="white", linewidth=1.0))
            ax_a.text(row["year"], y_pos, SIZE_CN[row["size"]],
                       ha="center", va="center",
                       fontsize=8.5,
                       color="white" if row["size"] != "none" else "#888",
                       fontweight="bold")
    ax_a.set_xlim(-0.6, 4.6)
    ax_a.set_ylim(-0.6, 2.6)
    ax_a.set_xticks(years)
    ax_a.set_xticklabels([f"Y{y}" for y in years], fontsize=10)
    ax_a.set_yticks(range(len(sites)))
    ax_a.set_yticklabels(sites[::-1], fontsize=10, fontweight="bold")
    ax_a.set_xlabel("年份", fontsize=9.5)
    ax_a.set_title("(a) DP 最优扩建时间轴",
                   fontsize=10.5, fontweight="bold", loc="left", pad=6)
    for spine in ["top", "right", "left"]:
        ax_a.spines[spine].set_visible(False)
    ax_a.tick_params(axis="y", length=0)

    # ===== (b) 年度建设投入对比 =====
    ax_b = fig.add_subplot(gs[0, 1])
    x = np.arange(len(years))
    width = 0.38
    ax_b.bar(x - width/2, cash_df["v2_build"], width,
              color="#9AA5B1", label="v2 一次性",
              edgecolor="white", linewidth=0.5)
    ax_b.bar(x + width/2, cash_df["v3_build"], width,
              color=NPG_COLORS[0], label="v3 DP 分批",
              edgecolor="white", linewidth=0.5)
    # 年度预算线
    from src.q2_siting.dp_optimizer import ANNUAL_BUDGET_CAP
    ax_b.axhline(ANNUAL_BUDGET_CAP, color="#E64B35", linestyle="--",
                  linewidth=0.9, alpha=0.7,
                  label=f"年度预算上限 {ANNUAL_BUDGET_CAP:.0f}")
    # 数值标注
    for i, v in enumerate(cash_df["v3_build"]):
        if v > 0:
            ax_b.text(i + width/2, v + 2, f"{v:.0f}",
                       ha="center", fontsize=7.5, color=NPG_COLORS[0])
    for i, v in enumerate(cash_df["v2_build"]):
        if v > 0:
            ax_b.text(i - width/2, v + 2, f"{v:.0f}",
                       ha="center", fontsize=7.5, color="#666")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"Y{y}" for y in years], fontsize=10)
    ax_b.set_xlabel("年份", fontsize=9.5)
    ax_b.set_ylabel("建设投入 (万元)", fontsize=9.5)
    ax_b.legend(loc="upper right", fontsize=8, frameon=False)
    ax_b.set_title("(b) 年度建设投入对比",
                   fontsize=10.5, fontweight="bold", loc="left", pad=6)
    ax_b.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax_b.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_b.spines[spine].set_visible(False)

    # ===== (c) 累计净现金流（折现后） =====
    ax_c = fig.add_subplot(gs[1, :])
    from src.q2_siting.dp_optimizer import DISCOUNT_RATE
    # 累计 PV
    pv_v2 = []
    pv_v3 = []
    cum_v2 = 0.0
    cum_v3 = 0.0
    for t, row in cash_df.iterrows():
        cum_v2 += row["v2_cashflow"] / (1 + DISCOUNT_RATE) ** t
        cum_v3 += row["v3_cashflow"] / (1 + DISCOUNT_RATE) ** t
        pv_v2.append(cum_v2)
        pv_v3.append(cum_v3)

    ax_c.plot(years, pv_v2, "-o", color="#9AA5B1", linewidth=2.2,
              markersize=8, markeredgecolor="white", markeredgewidth=1,
              label="v2 一次性建设")
    ax_c.plot(years, pv_v3, "-s", color=NPG_COLORS[0], linewidth=2.2,
              markersize=8, markeredgecolor="white", markeredgewidth=1,
              label="v3 DP 分批建设")
    # 区域填充：v3 vs v2 差异
    pv_v2_arr = np.array(pv_v2)
    pv_v3_arr = np.array(pv_v3)
    ax_c.fill_between(years, pv_v2_arr, pv_v3_arr,
                       where=(pv_v3_arr <= pv_v2_arr),
                       color=NPG_COLORS[0], alpha=0.10,
                       label=f"NPV 差 = {pv_v3[-1] - pv_v2[-1]:+.1f} 万")

    # 终点标注
    ax_c.annotate(f"NPV={pv_v2[-1]:.0f}万",
                   xy=(years[-1], pv_v2[-1]),
                   xytext=(8, 6), textcoords="offset points",
                   fontsize=9, color="#666", fontweight="bold")
    ax_c.annotate(f"NPV={pv_v3[-1]:.0f}万",
                   xy=(years[-1], pv_v3[-1]),
                   xytext=(8, -14), textcoords="offset points",
                   fontsize=9, color=NPG_COLORS[0], fontweight="bold")

    ax_c.axhline(0, color="#999", linewidth=0.6)
    ax_c.set_xticks(years)
    ax_c.set_xticklabels([f"Y{y}" for y in years], fontsize=10)
    ax_c.set_xlabel("年份（折现率 8%）", fontsize=9.5)
    ax_c.set_ylabel("累计净现值 PV (万元)", fontsize=9.5)
    ax_c.set_title("(c) 累计折现现金流：v2 一次性 vs v3 DP 分批",
                   fontsize=10.5, fontweight="bold", loc="left", pad=6)
    ax_c.legend(loc="lower right", fontsize=9, frameon=False)
    ax_c.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax_c.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_c.spines[spine].set_visible(False)

    fig.suptitle("Q2 v3 多阶段动态规划：滚动扩建路径与 NPV 比较",
                 fontsize=12, fontweight="bold",
                 x=0.07, ha="left", y=0.97)

    save_dual(fig, save_name)
    plt.close(fig)
    print("DP timeline figure saved")


if __name__ == "__main__":
    plot_dp_timeline()
