"""M/M/c 排队论可视化：ρ × 站点的 3 个视角 — 队长 / 等待 / 利用率排序。"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.viz.common import figsize_mm, NPG_COLORS, SCALE_COLORS, save_dual
from src.config import TABLES_DIR


SERVICE_CN = {
    "meal": "助餐", "day_care": "日间照料", "home_nursing": "上门护理",
    "rehab": "康复理疗", "bathing": "助浴", "emergency": "紧急救助",
}


def plot_queue_curves(save_name: str = "q2_queue_mmc"):
    df = pd.read_csv(TABLES_DIR / "q2_queue_analysis.csv",
                      encoding="utf-8-sig")
    df["service_cn"] = df["service"].map(SERVICE_CN)

    fig = plt.figure(figsize=figsize_mm(220, 110))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1],
                           left=0.06, right=0.97, top=0.84, bottom=0.16,
                           wspace=0.42)

    # ===== (a) 利用率 ρ 热力 site × service =====
    ax_a = fig.add_subplot(gs[0, 0])
    pivot_rho = df.pivot(index="site", columns="service_cn", values="rho")
    pivot_rho = pivot_rho[["助餐", "日间照料", "上门护理",
                            "康复理疗", "助浴", "紧急救助"]]
    cmap = plt.cm.RdYlGn_r  # 高 ρ = 红
    im_a = ax_a.imshow(pivot_rho.values, cmap=cmap, vmin=0, vmax=1.2,
                        aspect="auto")
    ax_a.set_xticks(range(len(pivot_rho.columns)))
    ax_a.set_xticklabels(pivot_rho.columns, fontsize=8.5, rotation=20, ha="right")
    ax_a.set_yticks(range(len(pivot_rho.index)))
    ax_a.set_yticklabels(pivot_rho.index, fontsize=10, fontweight="bold")
    for i, site in enumerate(pivot_rho.index):
        for j, svc in enumerate(pivot_rho.columns):
            v = pivot_rho.iloc[i, j]
            color = "white" if v > 0.65 or v < 0.15 else "#222"
            ax_a.text(j, i, f"{v:.2f}", ha="center", va="center",
                       fontsize=8, color=color, fontweight="bold")
    ax_a.set_title("(a) 高峰时段利用率 ρ",
                   fontsize=10.5, fontweight="bold", loc="left", pad=6)
    # 阈值线
    cbar_a = fig.colorbar(im_a, ax=ax_a, orientation="vertical",
                           fraction=0.04, pad=0.02)
    cbar_a.ax.tick_params(labelsize=7.5)
    cbar_a.set_label("ρ", fontsize=8.5, labelpad=2)

    # ===== (b) 各站点 各服务 平均等待时间 (分钟) =====
    ax_b = fig.add_subplot(gs[0, 1])
    df_plot = df[df["stable"] == True].copy()
    df_plot["wait_label"] = df_plot["site"] + "·" + df_plot["service_cn"]
    df_plot = df_plot.sort_values("avg_wait_min", ascending=True)
    df_plot = df_plot[df_plot["avg_wait_min"] >= 0]
    # 仅显示 wait > 0.05 分钟的（其他没意义）
    df_plot = df_plot[df_plot["avg_wait_min"] >= 0.05]
    colors_b = [SCALE_COLORS[df[(df["site"] == s.split("·")[0])
                                  & (df["service"] == k)].iloc[0]["scale"]]
                for s, k in zip(df_plot["wait_label"], df_plot["service"])]
    y_pos = np.arange(len(df_plot))
    bars = ax_b.barh(y_pos, df_plot["avg_wait_min"],
                      color=colors_b, edgecolor="white", linewidth=0.5)
    for b, w in zip(bars, df_plot["avg_wait_min"]):
        ax_b.text(b.get_width() + 0.15, b.get_y() + b.get_height()/2,
                   f"{w:.1f}", va="center", fontsize=7.5, color="#222")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(df_plot["wait_label"], fontsize=8)
    ax_b.set_xlabel("平均等待时间 (分钟)", fontsize=9.5)
    ax_b.set_title("(b) 高峰平均等待时间",
                   fontsize=10.5, fontweight="bold", loc="left", pad=6)
    ax_b.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax_b.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_b.spines[spine].set_visible(False)

    # ===== (c) 助餐这一关键瓶颈服务的 Erlang-C 曲线 =====
    ax_c = fig.add_subplot(gs[0, 2])
    from src.q2_siting.queueing import erlang_c
    rho_grid = np.linspace(0.05, 0.99, 100)
    for c, color in [(20, NPG_COLORS[3]), (60, NPG_COLORS[0])]:
        cc_vals = [erlang_c(c, r) for r in rho_grid]
        ax_c.plot(rho_grid, cc_vals, "-", color=color, linewidth=1.8,
                   label=f"c = {c} 员工")
    # 标三个站点的助餐点
    meal_df = df[df["service"] == "meal"].sort_values("scale")
    for _, row in meal_df.iterrows():
        c_staff = row["staff_c"]
        rho = row["rho"]
        cc_val = erlang_c(int(c_staff), float(rho))
        color = SCALE_COLORS[row["scale"]]
        ax_c.scatter(rho, cc_val, s=120, color=color,
                      edgecolor="black", linewidth=1.0, zorder=5)
        ax_c.annotate(f"{row['site']} 站\n(ρ={rho:.2f})",
                       xy=(rho, cc_val),
                       xytext=(-12 if rho > 0.92 else 6,
                               -22 if cc_val > 0.55 else 16),
                       textcoords="offset points",
                       fontsize=7.5, color=color, fontweight="bold",
                       arrowprops=dict(arrowstyle="-", color=color,
                                       lw=0.6, alpha=0.6))
    ax_c.axhline(0.5, color="#666", linestyle="--", linewidth=0.6,
                  alpha=0.6)
    ax_c.text(0.05, 0.52, "P(等待) = 50%", fontsize=7,
               color="#666", alpha=0.8)
    ax_c.set_xlim(0, 1.0)
    ax_c.set_ylim(0, 1.0)
    ax_c.set_xlabel("利用率 ρ", fontsize=9.5)
    ax_c.set_ylabel("等待概率 $C(c, \\rho)$", fontsize=9.5)
    ax_c.legend(loc="upper left", fontsize=8, frameon=False)
    ax_c.set_title("(c) 助餐高峰 Erlang-C 曲线",
                   fontsize=10.5, fontweight="bold", loc="left", pad=6)
    ax_c.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax_c.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_c.spines[spine].set_visible(False)

    fig.suptitle("Q2 M/M/c 排队论：高峰拥塞分析（揭示日均利用率掩盖的瓶颈）",
                 fontsize=11.5, fontweight="bold",
                 x=0.06, ha="left", y=0.96)

    save_dual(fig, save_name)
    plt.close(fig)
    print("M/M/c queue figure saved")


if __name__ == "__main__":
    plot_queue_curves()
