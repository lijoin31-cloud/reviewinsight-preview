"""绘制商品类别统计的中文图表。"""

from io import BytesIO
import os
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager, ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


BLUE = "#287C9E"
ORANGE = "#D47962"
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

    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for filename in ("msyh.ttc", "NotoSansSC-VF.ttf", "simhei.ttf"):
        path = windows_fonts / filename
        if path.is_file():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    raise RuntimeError("Matplotlib 未找到可用中文字体，无法绘制中文版图表。")


def _figure(title):
    fig = Figure(figsize=(9.2, 5.5), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    fig.suptitle(title, x=0.035, ha="left", fontsize=17, fontweight="bold", color=INK)
    return fig


def _axes(ax, labels, xlabel):
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel("商品类别", labelpad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, pad=6)


def _caption(ax, caption):
    ax.set_title(caption, loc="left", fontsize=9.3, color=MUTED, pad=10)


def _bottom_legend(fig, ax, columns=2):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=columns, frameon=False)


def _comment_counts(summary):
    fig = _figure("各商品类别的评论数量")
    ax = fig.subplots()
    _axes(ax, summary["category"], "评论数量（条）")
    _caption(ax, "按各类别的有效评论计数")
    bars = ax.barh(summary["category"], summary["total"], height=0.58, color=BLUE, label="有效评论")
    ax.bar_label(bars, labels=[f"{count:,}" for count in summary["total"]], padding=6, color=INK)
    ax.set_xlim(0, summary["total"].max() * 1.18)
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    _bottom_legend(fig, ax, columns=1)
    return fig


def _sentiment_counts(summary):
    fig = _figure("各商品类别的正负面评论分布")
    ax = fig.subplots()
    _axes(ax, summary["category"], "评论数量（条）")
    _caption(ax, "条形右侧标出该类别的正面与负面评论数量")
    ax.barh(summary["category"], summary["positive"], height=0.58, color=BLUE, label="正面")
    ax.barh(
        summary["category"], summary["negative"], left=summary["positive"],
        height=0.58, color=ORANGE, label="负面",
    )
    for index, row in enumerate(summary.itertuples(index=False)):
        ax.annotate(
            f"{row.positive:,} / {row.negative:,}", (row.total, index),
            xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK,
        )
    ax.set_xlim(0, summary["total"].max() * 1.26)
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    _bottom_legend(fig, ax)
    return fig


def _positive_rates(summary):
    fig = _figure("各商品类别的正面评论比例")
    ax = fig.subplots()
    _axes(ax, summary["category"], "正面评论比例")
    _caption(ax, "分母为各类别的有效评论总数")
    values = summary["positive_rate"].to_numpy()
    lower = summary["positive_ci_lower"].to_numpy()
    upper = summary["positive_ci_upper"].to_numpy()
    ax.errorbar(
        values, np.arange(len(summary)), xerr=[values - lower, upper - values],
        fmt="o", color=BLUE, markersize=5, capsize=3, elinewidth=1.5, label="比例及 Wilson 95% 置信区间",
    )
    for index, (value, high, low) in enumerate(zip(values, upper, lower, strict=True)):
        use_left = high > 0.91
        ax.annotate(
            f"{value:.2%}", (low if use_left else high, index),
            xytext=(-6 if use_left else 6, 0), textcoords="offset points",
            ha="right" if use_left else "left", va="center", fontsize=9, color=INK,
        )
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=0))
    _bottom_legend(fig, ax, columns=1)
    return fig


def _odds_ratios(coefficients, categories):
    contrast_order = [category for category in categories if category != "手机"]
    estimates = coefficients.set_index("term").loc[contrast_order]
    fig = _figure("商品类别与正面评价优势的关联")
    ax, details = fig.subplots(
        ncols=2, sharey=True, gridspec_kw={"width_ratios": [3.5, 1.2], "wspace": 0.03},
    )
    _axes(ax, estimates.index, "正面评价优势比 OR（对数尺度）")
    _caption(ax, "二元 Logistic 回归，参考类别为手机")
    odds = estimates["odds_ratio"].to_numpy()
    lower = estimates["or_ci_lower"].to_numpy()
    upper = estimates["or_ci_upper"].to_numpy()
    ax.set_xscale("log")
    ax.axvline(1, color=MUTED, linestyle="--", linewidth=1.1, label="与手机的优势相同")
    ax.errorbar(
        odds, np.arange(len(estimates)), xerr=[odds - lower, upper - odds],
        fmt="o", color=BLUE, markersize=5, capsize=3, elinewidth=1.5, label="OR 及 Wald 95% 置信区间",
    )
    ax.set_xlim(min(1, lower.min()) * 0.85, max(1, upper.max()) * 1.16)
    ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 3, 5, 7)))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())

    details.set_axis_off()
    details.set_title("OR（95% 置信区间）", loc="left", fontsize=9.3, color=MUTED, pad=10)
    for index, (ratio, low, high) in enumerate(zip(odds, lower, upper, strict=True)):
        details.text(
            0.01, index, f"{ratio:.3f}（{low:.3f}–{high:.3f}）", transform=details.get_yaxis_transform(),
            va="center", fontsize=9, color=INK,
        )
    _bottom_legend(fig, ax)
    return fig


def _save_figure(fig, path):
    with BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=DPI)
        with path.open("xb") as file:
            file.write(buffer.getbuffer())


def save_category_figures(summary, coefficients, destination):
    """保存四张主分析图，文件名与统计报告的链接保持一致。"""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    ordered = summary.sort_values(["total", "category"], ascending=[False, True]).reset_index(drop=True)
    style = {
        "font.family": _chinese_font_family(), "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "axes.unicode_minus": False,
    }
    with mpl.rc_context(style):
        charts = {
            "category_review_counts.png": _comment_counts(ordered),
            "category_sentiment_counts.png": _sentiment_counts(ordered),
            "category_positive_rates.png": _positive_rates(ordered),
            "category_logistic_or.png": _odds_ratios(coefficients, ordered["category"]),
        }
        for name, chart in charts.items():
            _save_figure(chart, destination / name)
