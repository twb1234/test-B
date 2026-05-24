"""AHP 满意度权重可视化：左 = 权重对比条形图，右 = 判断矩阵热力图。"""
import numpy as np
import matplotlib.pyplot as plt
from src.viz.common import figsize_mm, NPG_COLORS, save_dual
from src.q2_siting.ahp import compute_weights, JUDGMENT_MATRIX


def plot_ahp(save_name: str = "q2_ahp_weights"):
    res = compute_weights()
    weights_new = res["weights"]
    weights_legacy = [0.2, 0.3, 0.5]
    labels = ["S₁ 距离", "S₂ 响应", "S₃ 价格"]

    fig = plt.figure(figsize=figsize_mm(180, 90))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.0],
                           left=0.07, right=0.97, top=0.86, bottom=0.14,
                           wspace=0.35)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_mat = fig.add_subplot(gs[0, 1])

    # ===== 左：对比条形图（AHP vs 硬编码） =====
    x = np.arange(len(labels))
    width = 0.35
    bars1 = ax_bar.bar(x - width/2, weights_legacy, width,
                        color="#9AA5B1", label="v2 硬编码",
                        edgecolor="white", linewidth=0.5)
    bars2 = ax_bar.bar(x + width/2, weights_new, width,
                        color=NPG_COLORS[0], label="v3 AHP",
                        edgecolor="white", linewidth=0.5)
    # 数字标签
    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax_bar.text(b.get_x() + b.get_width()/2, h + 0.01,
                        f"{h:.3f}", ha="center", va="bottom",
                        fontsize=8.5, color="#222")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=10)
    ax_bar.set_ylabel("权重", fontsize=10)
    ax_bar.set_ylim(0, 0.75)
    ax_bar.legend(loc="upper left", fontsize=9, frameon=False)
    ax_bar.set_title("(a) AHP vs 硬编码权重对比",
                     fontsize=10.5, fontweight="bold",
                     loc="left", pad=8)
    ax_bar.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax_bar.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_bar.spines[spine].set_visible(False)

    # ===== 右：判断矩阵热力图 + CR =====
    cmap = plt.cm.RdBu_r
    A = JUDGMENT_MATRIX
    # 用 log 标度让 1/3, 1, 3 对称着色
    A_log = np.log(A) / np.log(9)
    im = ax_mat.imshow(A_log, cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    ax_mat.set_xticks(np.arange(3))
    ax_mat.set_yticks(np.arange(3))
    ax_mat.set_xticklabels(labels, fontsize=9.5)
    ax_mat.set_yticklabels(labels, fontsize=9.5)
    # 单元格内的值
    for i in range(3):
        for j in range(3):
            v = A[i, j]
            text = f"{v:.2f}" if v >= 1 else f"1/{1/v:.0f}"
            if abs(A_log[i, j]) > 0.5:
                color = "white"
            else:
                color = "#222"
            ax_mat.text(j, i, text, ha="center", va="center",
                        fontsize=9.5, fontweight="bold", color=color)

    ax_mat.set_title("(b) 判断矩阵 A (Saaty 1-9 标度)",
                     fontsize=10.5, fontweight="bold",
                     loc="left", pad=8)

    # CR 信息框
    cr_text = (f"$\\lambda_{{\\max}}$ = {res['lambda_max']:.4f}\n"
               f"CI = {res['CI']:.4f}\n"
               f"RI = {res['RI']:.4f}\n"
               f"$\\bf{{CR={res['CR']:.4f}}}$ "
               f"({'通过' if res['consistent'] else '未通过'} <0.1)")
    ax_mat.text(1.15, 0.5, cr_text, transform=ax_mat.transAxes,
                fontsize=8.5, va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.25",
                          facecolor="#F0F4FA", edgecolor="#3C5488",
                          linewidth=0.8),
                linespacing=1.5)

    fig.suptitle("Q2 满意度权重的 AHP 确定",
                 fontsize=12, fontweight="bold",
                 x=0.07, ha="left", y=0.97)

    save_dual(fig, save_name)
    plt.close(fig)
    print("AHP weight figure saved")


if __name__ == "__main__":
    plot_ahp()
