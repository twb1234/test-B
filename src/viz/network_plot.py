"""小区-站点拓扑网络图（参考 ECharts force-directed graph）。"""
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from src.viz.common import (figdir, figsize_mm, NPG_COLORS, SCALE_COLORS)
from src.config import COMMUNITIES, SERVICE_RADIUS_M


def plot_network(config, assign, distance_df, save_name="q2_network.png"):
    """节点 = 小区；连边按 ≤1000m 阈值；站点高亮；指派关系红色加粗。"""
    G = nx.Graph()
    G.add_nodes_from(COMMUNITIES)
    for i in range(len(COMMUNITIES)):
        for j in range(i + 1, len(COMMUNITIES)):
            ci, cj = COMMUNITIES[i], COMMUNITIES[j]
            d = distance_df.loc[ci, cj]
            if d <= SERVICE_RADIUS_M:
                G.add_edge(ci, cj, weight=1000 / max(d, 100))

    pos = nx.kamada_kawai_layout(G, weight="weight")

    fig, ax = plt.subplots(figsize=figsize_mm(160, 130))
    nx.draw_networkx_edges(G, pos, alpha=0.3, edge_color="gray",
                            width=0.6, ax=ax)

    # 指派边（红色加粗）
    assign_edges = [(c, s) for c, s in assign.items()
                    if s is not None and c != s]
    if assign_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=assign_edges,
            edge_color=NPG_COLORS[0], width=1.8, alpha=0.85, ax=ax)

    # 非站点节点
    non_station = [c for c in COMMUNITIES if config[c] is None]
    nx.draw_networkx_nodes(G, pos, nodelist=non_station,
                            node_color="#E8E8E8", node_size=320,
                            edgecolors="gray", linewidths=0.7, ax=ax)
    # 站点节点按规模
    for scale in ["small", "medium", "large"]:
        ns = [c for c in COMMUNITIES if config[c] == scale]
        if ns:
            sz = {"small": 800, "medium": 1300, "large": 1900}[scale]
            nx.draw_networkx_nodes(
                G, pos, nodelist=ns,
                node_color=SCALE_COLORS[scale], node_size=sz,
                edgecolors="black", linewidths=1.0, ax=ax)
    # 标签
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold",
                             font_color="black", ax=ax)

    # 图例
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SCALE_COLORS["small"],
               markeredgecolor="black", markersize=9, label="小型站"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SCALE_COLORS["medium"],
               markeredgecolor="black", markersize=12, label="中型站"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SCALE_COLORS["large"],
               markeredgecolor="black", markersize=15, label="大型站"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#E8E8E8",
               markeredgecolor="gray", markersize=7, label="非站点小区"),
        Line2D([0], [0], color=NPG_COLORS[0], linewidth=1.8, label="指派关系"),
        Line2D([0], [0], color="gray", alpha=0.5, linewidth=0.6, label="≤1000m 可达"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
              title="图例")
    ax.set_title("Q2: 小区-站点拓扑网络（力导向布局）", fontsize=11, pad=10)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(figdir() / save_name)
    plt.close()


def main():
    from src.data.loader import load_distance_matrix
    from src.q2_siting.optimizer import find_optimal
    best = find_optimal(120, verbose=False)
    plot_network(best["config"], best["detail"]["assign"],
                 load_distance_matrix())
    print("Network plot saved")


if __name__ == "__main__":
    main()
