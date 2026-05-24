"""Q4 情景对比的 3D bar 图（参考 ECharts bar3D）。"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from src.viz.common import figdir, figsize_mm, NPG_COLORS
from src.config import TABLES_DIR


def plot_scenario_3d():
    df = pd.read_csv(TABLES_DIR / "q4_sensitivity_comparison.csv")
    metrics = ["coverage", "avg_satisfaction", "n_sites"]
    metric_labels = ["覆盖率", "满意度", "站点数/6"]
    n_scen = len(df)
    n_met = len(metrics)

    z_data = np.zeros((n_scen, n_met))
    for i, m in enumerate(metrics):
        vals = df[m].values
        if m == "n_sites":
            z_data[:, i] = vals / 6.0
        else:
            z_data[:, i] = vals

    fig = plt.figure(figsize=figsize_mm(180, 130))
    ax = fig.add_subplot(111, projection="3d")
    xs, ys = np.meshgrid(np.arange(n_scen), np.arange(n_met), indexing="ij")
    xs, ys = xs.flatten(), ys.flatten()
    zs = np.zeros_like(xs, dtype=float)
    dx = dy = 0.6
    dz = z_data.flatten()

    colors = [NPG_COLORS[int(x)] for x in xs]
    ax.bar3d(xs, ys, zs, dx, dy, dz, color=colors, edgecolor="black",
              linewidth=0.3, alpha=0.92, shade=True)

    ax.set_xticks(np.arange(n_scen) + dx / 2)
    ax.set_xticklabels(df["scenario"].tolist(), rotation=15,
                        ha="right", fontsize=8)
    ax.set_yticks(np.arange(n_met) + dy / 2)
    ax.set_yticklabels(metric_labels, fontsize=9)
    ax.set_zlabel("归一化值")
    ax.set_title("Q4 情景 × 指标 3D 对比", fontsize=11, pad=15)
    ax.view_init(elev=25, azim=-60)

    # 在柱顶标数值
    for x, y, z in zip(xs, ys, dz):
        ax.text(x + dx / 2, y + dy / 2, z + 0.02, f"{z:.2f}",
                ha="center", fontsize=6.5)

    plt.tight_layout()
    plt.savefig(figdir() / "q4_scenario_3d.png")
    plt.close()


def main():
    plot_scenario_3d()
    print("3D scenario plot saved")


if __name__ == "__main__":
    main()
