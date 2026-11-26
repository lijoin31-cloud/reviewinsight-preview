"""绘制不同主题数量的留出困惑度与主题一致性。"""

from io import BytesIO
import os
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager, ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


BLUE = "#287C9E"
INK = "#203247"
MUTED = "#506478"
GRID = "#DDE5EC"
DPI = 250


def _chinese_font_family():
    preferred = ("Microsoft YaHei", "Noto Sans SC", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei")
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    for family in preferred:
        if family in available:
            return family

    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for filename in ("msyh.ttc", "NotoSansSC-VF.ttf", "simhei.ttf"):
        path = fonts / filename
        if path.is_file():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    raise RuntimeError("Matplotlib 未找到绘制候选评估图所需的中文字体。")


def _metric_figure(k, means, minimums, maximums, *, title, caption, ylabel, decimals):
    if not np.isfinite(np.column_stack((means, minimums, maximums))).all():
        raise ValueError(f"{ylabel}存在非有限值，无法绘图。")
    if np.any((means < minimums - 1e-12) | (means > maximums + 1e-12)):
        raise ValueError(f"{ylabel}的均值应位于种子最小值与最大值之间。")

    fig = Figure(figsize=(8.8, 4.9), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    fig.suptitle(title, x=0.04, ha="left", fontsize=17, fontweight="bold", color=INK)
    ax = fig.subplots()
    ax.set_title(caption, loc="left", fontsize=10, color=MUTED, pad=10)
    ax.set_xlabel("主题数量 K", labelpad=8)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.set_xticks(k)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter(f"{{x:,.{decimals}f}}"))

    ax.plot(k, means, color=BLUE, marker="o", markersize=5.5, linewidth=1.65, label="三次初始化的均值")
    ax.errorbar(
        k, means, yerr=np.maximum([means - minimums, maximums - means], 0),
        fmt="none", ecolor=MUTED, elinewidth=1.2, capsize=4, zorder=2,
        label="误差线表示种子最小值至最大值",
    )
    for x, mean, top in zip(k, means, maximums, strict=True):
        ax.annotate(
            f"{mean:,.{decimals}f}", (x, top), xytext=(0, 8), textcoords="offset points",
            ha="center", fontsize=9, color=INK,
        )

    low = float(minimums.min())
    high = float(maximums.max())
    span = max(high - low, 0.02 * abs(high), 10 ** (-decimals))
    ax.set_ylim(low - 0.12 * span, high + 0.22 * span)
    ax.margins(x=0.09)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    return fig


def save_candidate_figures(summary, destination: Path):
    """保存两张 250 dpi PNG，误差线表示初始化的最小值与最大值。"""
    plots = (
        (
            "perplexity", "candidate_perplexity.png", "不同主题数量的留出困惑度",
            "在同一留出词频矩阵上计算，较低值表示更好的词频拟合", "近似留出困惑度", 1,
        ),
        (
            "coherence", "candidate_coherence.png", "不同主题数量的主题一致性",
            "基于同一批留出评论和每个主题的前 15 个关键词", "主题一致性（c_v）", 3,
        ),
    )
    k = summary["k"].to_numpy(dtype=float)
    if not len(k) or not np.isfinite(k).all() or np.any((k <= 0) | (k % 1 != 0)) or len(np.unique(k)) != len(k):
        raise ValueError("主题数量 K 必须是唯一的正整数。")
    order = np.argsort(k)
    ordered = summary.iloc[order]
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": _chinese_font_family(), "font.size": 10, "axes.unicode_minus": False,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED,
    }
    with mpl.rc_context(style):
        for key, filename, title, caption, ylabel, decimals in plots:
            means = ordered[f"{key}_mean"].to_numpy(dtype=float)
            minimums = ordered[f"{key}_min"].to_numpy(dtype=float)
            maximums = ordered[f"{key}_max"].to_numpy(dtype=float)
            fig = _metric_figure(
                k[order], means, minimums, maximums, title=title, caption=caption, ylabel=ylabel, decimals=decimals,
            )
            with BytesIO() as buffer:
                fig.savefig(buffer, format="png", dpi=DPI)
                with (destination / filename).open("xb") as file:
                    file.write(buffer.getbuffer())
