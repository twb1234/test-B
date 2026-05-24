"""Q3 衍生：10 小区 5 维满意度雷达对比。"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.viz.common import (figdir, figsize_mm, save_dual, NPG_COLORS)
from src.config import COMMUNITIES, TABLES_DIR


def plot_satisfaction_radar():
    """5 维雷达：S1 距离 / S2 响应 / S3 价格 / 覆盖 / 可及性。"""
    sat_df = pd.read_csv(TABLES_DIR / "q3_satisfaction_breakdown.csv")
    scaling = pd.read_csv(TABLES_DIR / "q1_3_scaling_factors.csv")
    afford = scaling.groupby("community")["scale_factor"].mean().to_dict()

    rows = []
    for c in COMMUNITIES:
        sr = sat_df[sat_df["community"] == c].iloc[0]
        rows.append({
            "community": c,
            "S1": sr["S1_w"] / 0.2,
            "S2": sr["S2_w"] / 0.3,
            "S3": sr["S3_w"] / 0.5,
            "Coverage": 1.0 if sr["total"] > 0 else 0.0,
            "Accessibility": afford.get(c, 1.0),
        })
    df = pd.DataFrame(rows)

    dims = ["S1 距离", "S2 响应", "S3 价格", "覆盖", "可及性"]
    keys = ["S1", "S2", "S3", "Coverage", "Accessibility"]
    N = len(dims)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=figsize_mm(150, 140),
                           subplot_kw=dict(projection="polar"))
    for i, (_, r) in enumerate(df.iterrows()):
        values = [r[k] for k in keys] + [r[keys[0]]]
        color = NPG_COLORS[i % len(NPG_COLORS)]
        ax.plot(angles, values, "-o", color=color, linewidth=1.3,
                markersize=4, label=r["community"], alpha=0.85)
        ax.fill(angles, values, color=color, alpha=0.07)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dims, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7,
                       color="#888")
    ax.set_rlabel_position(45)
    ax.legend(loc="center left", bbox_to_anchor=(1.18, 0.5),
              title="小区", ncol=1, fontsize=8)
    ax.set_title("10 小区 5 维满意度雷达", fontsize=12, pad=22,
                 fontweight="bold")
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    save_dual(fig, "q3_satisfaction_radar")
    plt.close()


def main():
    plot_satisfaction_radar()
    print("F-2 Radar saved")


if __name__ == "__main__":
    main()
