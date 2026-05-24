"""Nature 期刊风格的全局 matplotlib 配置 + NPG (ggsci) 调色板 + 工具函数。

参考：
- Nature Author Guidelines: https://www.nature.com/nature/for-authors/formatting-guide
- ggsci R 包的 npg 调色板（Nature Publishing Group 配色）
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np

# ---- NPG (Nature Publishing Group) 调色板 ----
NPG_COLORS = [
    "#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F",
    "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85",
]
NPG_CMAP_QUAL = ListedColormap(NPG_COLORS, name="npg_qual")
# 顺序色：白 → NPG 红
NPG_CMAP_SEQ = LinearSegmentedColormap.from_list(
    "npg_reds", ["#FFFFFF", "#FCE7E2", "#F39B7F", "#E64B35", "#9C2A1A"])

# 三类老人 / 三种规模 的固定语义色（自理 = 青蓝，半失能 = 橘粉，失能 = 红）
ELDER_COLORS = {"self_care": "#4DBBD5", "semi_disabled": "#F39B7F", "disabled": "#E64B35"}
SCALE_COLORS = {"small": "#4DBBD5", "medium": "#F39B7F", "large": "#E64B35"}

# ---- 字体 ----
_FONT_CANDIDATES = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                    "WenQuanYi Micro Hei", "PingFang SC"]
_avail = {f.name for f in fm.fontManager.ttflist}
_chosen = next((c for c in _FONT_CANDIDATES if c in _avail), None)

# ---- 期刊字号标准（Nature 7-9 pt 双栏宽 183 mm） ----
JOURNAL_FONT = {
    "title":      11,   # figure suptitle
    "subtitle":   9.5,  # panel title (a)(b)(c)
    "label":      8.5,  # axis label
    "tick":       7.5,  # tick label
    "legend":     8,    # legend
    "annot":      7,    # in-figure annotation / data label
    "annot_tiny": 6.5,  # 拥挤情况下的最小字号
}

# ---- CVD-safe 调色板（Okabe-Ito 8 色 + 灰）—— 色盲友好替代 NPG_COLORS 部分场景 ----
CVD_COLORS = [
    "#0072B2", "#D55E00", "#009E73", "#F0E442",
    "#56B4E9", "#E69F00", "#CC79A7", "#000000",
]

# ---- 全局 rcParams ----
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ([_chosen] if _chosen else []) + ["DejaVu Sans", "Arial"],
    "font.size": JOURNAL_FONT["tick"],
    "axes.titlesize": JOURNAL_FONT["subtitle"],
    "axes.labelsize": JOURNAL_FONT["label"],
    "xtick.labelsize": JOURNAL_FONT["tick"],
    "ytick.labelsize": JOURNAL_FONT["tick"],
    "legend.fontsize": JOURNAL_FONT["legend"],
    "figure.titlesize": JOURNAL_FONT["title"],
    "axes.unicode_minus": False,

    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.axisbelow": True,

    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,

    "lines.linewidth": 1.4,
    "patch.linewidth": 0.4,

    "legend.frameon": False,
    "legend.handlelength": 1.5,

    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "savefig.facecolor": "white",

    "axes.prop_cycle": plt.cycler(color=NPG_COLORS),
})


def figdir():
    from src.config import FIGURES_DIR
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR


def mm_to_inch(mm: float) -> float:
    """Nature 期刊常用宽度：单栏 89 mm，双栏 183 mm。"""
    return mm / 25.4


def figsize_mm(width_mm: float, height_mm: float) -> tuple:
    return (mm_to_inch(width_mm), mm_to_inch(height_mm))


def add_panel_label(ax, letter: str, x: float = -0.13, y: float = 1.04,
                    fontsize: int = 12):
    """在子图左上角加面板字母（a, b, c, ...）。"""
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="top", ha="left")


def add_panel_labels(axes, start_idx: int = 0, **kwargs):
    """批量加面板字母，axes 可以是 ndarray 或 list。"""
    letters = "abcdefghijklmnop"
    for i, ax in enumerate(np.array(axes).flat):
        add_panel_label(ax, letters[i + start_idx], **kwargs)


def style_axes(ax, ygrid: bool = False):
    """对单个 ax 做最后微调：可选轻 y grid。"""
    if ygrid:
        ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)


def save_dual(fig, name: str, *, png: bool = True, pdf: bool = True):
    """保存图为 PNG + PDF 两份到 figdir()。"""
    d = figdir()
    if png:
        fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight",
                    pad_inches=0.15, facecolor="white")
    if pdf:
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight",
                    pad_inches=0.15, facecolor="white")


def insight_box(ax, text: str, *, xy=(0.02, 0.98), va: str = "top",
                ha: str = "left", color: str = "#3C5488",
                bg: str = "#F0F4FA", fontsize: int = 8):
    """在 ax 上加圆角注释 box（callout 风）。"""
    ax.text(xy[0], xy[1], text, transform=ax.transAxes,
            fontsize=fontsize, va=va, ha=ha, color=color,
            bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.3",
                      facecolor=bg, edgecolor=color, linewidth=0.6))


def kpi_card(ax, label: str, value: str, sublabel: str = "",
             color: str = "#3C5488"):
    """KPI 卡片：label / 大数字 value / 小注 sublabel。"""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.78, label, fontsize=9, ha="center", color="#666666")
    ax.text(0.5, 0.5, value, fontsize=22, fontweight="bold",
            ha="center", color=color)
    if sublabel:
        ax.text(0.5, 0.22, sublabel, fontsize=8, ha="center", color="#888888")


def label_with_halo(ax, x, y, text, *, color="#222", fontsize=None,
                     halo_color="white", halo_width=2.5, **kwargs):
    """带白色描边的文字 — 避免与背景图线重叠时不可读。"""
    import matplotlib.patheffects as pe
    if fontsize is None:
        fontsize = JOURNAL_FONT["annot"]
    txt = ax.text(x, y, text, color=color, fontsize=fontsize, **kwargs)
    txt.set_path_effects([
        pe.Stroke(linewidth=halo_width, foreground=halo_color),
        pe.Normal(),
    ])
    return txt


def panel_letter(ax, letter: str, *, dx: float = 0.0, dy: float = 0.0):
    """期刊一致的 panel 字母 (a)(b)(c)：左上角同字号同位置。"""
    ax.text(-0.10 + dx, 1.04 + dy, f"({letter})", transform=ax.transAxes,
            fontsize=JOURNAL_FONT["subtitle"] + 0.5,
            fontweight="bold", va="bottom", ha="left",
            color="#222")


def tight_legend_outside(ax, *, loc="upper right", **kwargs):
    """统一图例样式：外置 + 紧凑 + 无边框。"""
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("fontsize", JOURNAL_FONT["legend"])
    kwargs.setdefault("handletextpad", 0.5)
    kwargs.setdefault("columnspacing", 1.2)
    return ax.legend(loc=loc, **kwargs)
