"""Q3 主图：补贴-收入-成本-利润 Sankey 流图。

设计：3 列节点
- 左列：服务收入、政府补贴（按站点拆分上色）
- 中列：3 个服务站（C / G / H）
- 右列：运营成本、净利润

每条带：贝塞尔流带，宽度 ∝ 金额（千元）。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from src.viz.common import (figsize_mm, NPG_COLORS, SCALE_COLORS, save_dual)
from src.config import TABLES_DIR, SCALE_CN

# 收入来源 / 资金去向 用语义色
SRC_COLORS = {"service": "#4DBBD5", "subsidy": "#F39B7F"}
SINK_COLORS = {"op_cost": "#7E6148", "profit": "#00A087"}


def _bezier_band(x0, y0_top, y0_bot, x1, y1_top, y1_bot,
                 color, alpha=0.55, n_pts=50):
    """两端为竖直边、中间为平滑 S 型的流带。"""
    t = np.linspace(0, 1, n_pts)
    x_mid_a = x0 + 0.5 * (x1 - x0)
    x_mid_b = x0 + 0.5 * (x1 - x0)
    top_x = ((1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * x_mid_a
             + 3 * (1 - t) * t ** 2 * x_mid_b + t ** 3 * x1)
    top_y = ((1 - t) ** 3 * y0_top + 3 * (1 - t) ** 2 * t * y0_top
             + 3 * (1 - t) * t ** 2 * y1_top + t ** 3 * y1_top)
    bot_x = top_x[::-1]
    bot_y = ((1 - t) ** 3 * y0_bot + 3 * (1 - t) ** 2 * t * y0_bot
             + 3 * (1 - t) * t ** 2 * y1_bot + t ** 3 * y1_bot)
    bot_y = bot_y[::-1]
    xs = np.concatenate([top_x, bot_x])
    ys = np.concatenate([top_y, bot_y])
    return Polygon(np.column_stack([xs, ys]), closed=True,
                   facecolor=color, edgecolor="none", alpha=alpha)


def plot_subsidy_sankey(save_name="q3_subsidy_sankey"):
    df = pd.read_csv(TABLES_DIR / "q3_station_summary.csv",
                      encoding="utf-8-sig")
    sites = df["site"].tolist()
    # 千元 单位
    revenue = (df["service_profit"] / 1000).values
    subsidy = (df["subsidy_used"] / 1000).values
    op_cost = (df["annual_op_cost"] / 1000).values
    profit = (df["annual_profit"] / 1000).values
    inflow = revenue + subsidy

    # 总值（用于左/右列堆叠高度）
    tot_revenue = revenue.sum()
    tot_subsidy = subsidy.sum()
    tot_op = op_cost.sum()
    tot_profit = profit.sum()
    total = tot_revenue + tot_subsidy  # = tot_op + tot_profit

    # ---- 几何参数 ----
    fig, ax = plt.subplots(figsize=figsize_mm(200, 115))
    bar_w = 0.18
    x_left, x_mid, x_right = 0.0, 1.6, 3.2

    gap_v = total * 0.03
    color_site = {s: SCALE_COLORS[sc] for s, sc in
                  zip(sites, df["scale"])}

    # ============ 左列：service / subsidy 两个大块 ============
    # 各站点对左列两块的贡献，按 site 顺序堆叠
    y = total + 2 * gap_v  # 起点
    left_nodes = {}  # (src, site) -> (top_y, bot_y)
    for src_name, vals in [("service", revenue), ("subsidy", subsidy)]:
        for i, s in enumerate(sites):
            v = vals[i]
            left_nodes[(src_name, s)] = (y, y - v)
            y -= v
        y -= gap_v  # 块间 gap

    # 左列：画两个大色块（每块由 3 段同色组成，但 service 蓝、subsidy 粉）
    for src_name in ["service", "subsidy"]:
        top = left_nodes[(src_name, sites[0])][0]
        bot = left_nodes[(src_name, sites[-1])][1]
        ax.add_patch(plt.Rectangle((x_left - bar_w, bot), bar_w, top - bot,
                                    facecolor=SRC_COLORS[src_name],
                                    edgecolor="white", linewidth=1.2,
                                    zorder=3))
        # 标签
        cn = "服务收入" if src_name == "service" else "政府补贴"
        amt = tot_revenue if src_name == "service" else tot_subsidy
        ax.text(x_left - bar_w - 0.08, (top + bot) / 2,
                f"{cn}\n{amt:.0f}k",
                ha="right", va="center", fontsize=9, fontweight="bold",
                color=SRC_COLORS[src_name], linespacing=1.4)

    # ============ 中列：3 个站点节点 ============
    y = total + 2 * gap_v
    mid_nodes = {}  # site -> (top_y, bot_y)
    for i, s in enumerate(sites):
        v = inflow[i]
        mid_nodes[s] = (y, y - v)
        y -= v
        y -= gap_v

    for s in sites:
        top, bot = mid_nodes[s]
        ax.add_patch(plt.Rectangle((x_mid - bar_w / 2, bot), bar_w, top - bot,
                                    facecolor=color_site[s],
                                    edgecolor="white", linewidth=1.2,
                                    zorder=3))
        ax.text(x_mid, (top + bot) / 2,
                f"{s}\n{SCALE_CN[df.iloc[sites.index(s)]['scale']]}\n{inflow[sites.index(s)]:.0f}k",
                ha="center", va="center", fontsize=8.5, color="white",
                fontweight="bold", zorder=4, linespacing=1.3)

    # ============ 右列：op_cost / profit ============
    # op_cost 巨大，profit 很小 — 各站点也分别贡献
    y = total + 2 * gap_v
    right_nodes = {}
    for sink_name, vals in [("op_cost", op_cost), ("profit", profit)]:
        for i, s in enumerate(sites):
            v = max(vals[i], 0.0)  # 避免负值
            right_nodes[(sink_name, s)] = (y, y - v)
            y -= v
        y -= gap_v

    for sink_name in ["op_cost", "profit"]:
        top = right_nodes[(sink_name, sites[0])][0]
        bot = right_nodes[(sink_name, sites[-1])][1]
        ax.add_patch(plt.Rectangle((x_right, bot), bar_w, top - bot,
                                    facecolor=SINK_COLORS[sink_name],
                                    edgecolor="white", linewidth=1.2,
                                    zorder=3))
        cn = "运营成本" if sink_name == "op_cost" else "净利润"
        amt = tot_op if sink_name == "op_cost" else tot_profit
        ax.text(x_right + bar_w + 0.08, (top + bot) / 2,
                f"{cn}\n{amt:.1f}k",
                ha="left", va="center", fontsize=9, fontweight="bold",
                color=SINK_COLORS[sink_name], linespacing=1.4)

    # ============ 流带：左→中 ============
    # 每个 (src, site) 块 → 中列对应 site 的对应 sub-band
    # 中列站点节点内部按 (service, subsidy) 上下分两段
    mid_subbands = {}
    for s in sites:
        top, bot = mid_nodes[s]
        v_s = revenue[sites.index(s)]
        v_b = subsidy[sites.index(s)]
        mid_subbands[("service", s)] = (top, top - v_s)
        mid_subbands[("subsidy", s)] = (top - v_s, bot)

    for src in ["service", "subsidy"]:
        for s in sites:
            l_top, l_bot = left_nodes[(src, s)]
            m_top, m_bot = mid_subbands[(src, s)]
            band = _bezier_band(x_left, l_top, l_bot,
                                x_mid - bar_w / 2, m_top, m_bot,
                                color=SRC_COLORS[src], alpha=0.45)
            ax.add_patch(band)

    # ============ 流带：中→右 ============
    # 中列每个站点内部按 (op_cost, profit) 上下两段
    mid_outbands = {}
    for s in sites:
        top, bot = mid_nodes[s]
        v_o = op_cost[sites.index(s)]
        v_p = profit[sites.index(s)]
        # 因 profit 极小，op 几乎占满
        mid_outbands[("op_cost", s)] = (top, top - v_o)
        mid_outbands[("profit", s)] = (top - v_o, bot)

    for sink in ["op_cost", "profit"]:
        for s in sites:
            m_top, m_bot = mid_outbands[(sink, s)]
            r_top, r_bot = right_nodes[(sink, s)]
            band = _bezier_band(x_mid + bar_w / 2, m_top, m_bot,
                                x_right, r_top, r_bot,
                                color=SINK_COLORS[sink], alpha=0.45)
            ax.add_patch(band)

    # 各列下方加 stage 标签
    ax.text(x_left - bar_w / 2, -gap_v * 2, "收入来源",
            ha="center", va="top", fontsize=8.5, color="#666",
            fontweight="bold")
    ax.text(x_mid, -gap_v * 2, "服务站",
            ha="center", va="top", fontsize=8.5, color="#666",
            fontweight="bold")
    ax.text(x_right + bar_w / 2, -gap_v * 2, "资金去向",
            ha="center", va="top", fontsize=8.5, color="#666",
            fontweight="bold")

    # 关键数字注释
    ratio = tot_subsidy / total * 100
    ax.text(0.5, 1.0, f"补贴占总收入 {ratio:.1f}%   ·   "
                       f"利润率 ≈ {tot_profit/tot_op*100:.2f}%（保本微利）",
            transform=ax.transAxes, fontsize=8.5, color="#3C5488",
            ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.4,rounding_size=0.25",
                      facecolor="#F0F4FA", edgecolor="#3C5488",
                      linewidth=0.6))

    ax.set_xlim(x_left - bar_w - 1.4, x_right + bar_w + 1.4)
    ax.set_ylim(-gap_v * 5, total + 4 * gap_v)
    ax.axis("off")
    fig.suptitle("Q3 资金流：服务收入 + 政府补贴 → 服务站 → 运营成本 + 利润",
                 fontsize=11.5, fontweight="bold", x=0.04, ha="left", y=0.98)

    save_dual(fig, save_name)
    plt.close(fig)
    print("subsidy sankey saved")


def main():
    plot_subsidy_sankey()


if __name__ == "__main__":
    main()
