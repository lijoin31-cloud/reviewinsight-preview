"""绘制手机属性命中、情感状态和 Logistic 回归的中文图表。"""

from pathlib import Path

import matplotlib as mpl
from matplotlib import ticker
import numpy as np

from category_plots import (
    BLUE, INK, MUTED, ORANGE,
    _axes, _bottom_legend, _caption, _chinese_font_family, _figure, _save_figure,
)


STATUS_STYLE = (
    ("positive", "正面", BLUE, "white"),
    ("negative", "负面", ORANGE, INK),
    ("mixed", "混合", "#7D63A3", "white"),
    ("uncertain", "不确定", "#E7B66B", INK),
    ("not_detected", "词典未命中", "#CCD5DF", INK),
)


def _phone_axes(ax, labels, xlabel):
    _axes(ax, labels, xlabel)
    ax.set_ylabel("手机商品属性", labelpad=12)


def _mention_counts(summary):
    fig = _figure("手机评论各属性的词典命中数量")
    ax = fig.subplots()
    _phone_axes(ax, summary["aspect"], "词典命中评论数（条）")
    _caption(ax, "括号内比例以全部手机评论为分母")
    bars = ax.barh(summary["aspect"], summary["mentions"], height=0.58, color=BLUE, label="词典命中")
    ax.bar_label(
        bars, labels=[f"{row.mentions:,}（{row.mention_rate:.2%}）" for row in summary.itertuples(index=False)],
        padding=6, color=INK,
    )
    ax.set_xlim(0, max(summary["mentions"].max(), 1) * 1.30)
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    _bottom_legend(fig, ax, columns=1)
    return fig


def _sentiment_distribution(summary):
    fig = _figure("手机属性的情感状态与明确正面比例")
    fig.set_size_inches(11.4, 5.5)
    counts, rates = fig.subplots(ncols=2, sharey=True, gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.07})
    labels = summary["aspect"]
    rows = np.arange(len(summary))
    total = summary["total"].max()
    _phone_axes(counts, labels, "手机评论数量（条）")
    _caption(counts, "每个属性均以全部手机评论为计数范围")
    offset = np.zeros(len(summary))
    for column, label, color, text_color in STATUS_STYLE:
        values = summary[column].to_numpy()
        counts.barh(rows, values, left=offset, height=0.6, color=color, label=label)
        for row, length in enumerate(values):
            if length >= total * 0.055:
                counts.text(
                    offset[row] + length / 2, row, f"{length:,}", ha="center", va="center",
                    color=text_color, fontsize=9,
                )
        offset += values
    counts.set_xlim(0, total * 1.02)
    counts.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

    _phone_axes(rates, labels, "正面比例及 Wilson 95% 置信区间")
    rates.set_ylabel("")
    rates.tick_params(axis="y", labelleft=False)
    _caption(rates, "仅以明确正面或负面的评论为分母")
    valid = summary["n_clear"].gt(0).to_numpy()
    points = summary.loc[valid, "positive_rate"].to_numpy()
    lower = summary.loc[valid, "positive_ci_lower"].to_numpy()
    upper = summary.loc[valid, "positive_ci_upper"].to_numpy()
    rates.errorbar(
        points, rows[valid], xerr=[points - lower, upper - points],
        color=BLUE, fmt="o", markersize=5, capsize=3, elinewidth=1.5,
    )
    for row, point, low, high in zip(rows[valid], points, lower, upper, strict=True):
        use_left = high > 0.85
        rates.annotate(
            f"{point:.2%}", (low if use_left else high, row),
            xytext=(-6 if use_left else 6, 0), textcoords="offset points",
            ha="right" if use_left else "left", va="center", fontsize=9, color=INK,
        )
    for row in rows[~valid]:
        rates.text(0.5, row, "明确正负为 0 条", va="center", ha="center", fontsize=9, color=MUTED)
    rates.set_xlim(0, 1)
    rates.xaxis.set_major_locator(ticker.MultipleLocator(0.25))
    rates.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=0))
    _bottom_legend(fig, counts, columns=len(STATUS_STYLE))
    return fig


def _phone_odds_ratios(coefficients, aspects):
    estimates = coefficients.set_index("term").loc[list(aspects)]
    fig = _figure("手机属性命中与整评情感的关联")
    ax, details = fig.subplots(
        ncols=2, sharey=True, gridspec_kw={"width_ratios": [3.5, 1.2], "wspace": 0.03},
    )
    _phone_axes(ax, estimates.index, "原始整评正面优势比 OR（对数尺度）")
    _caption(ax, "参照为同一属性词典未命中，回归同时控制其他五项属性")
    odds = estimates["odds_ratio"].to_numpy()
    lower = estimates["or_ci_lower"].to_numpy()
    upper = estimates["or_ci_upper"].to_numpy()
    ax.set_xscale("log")
    ax.axvline(1, color=MUTED, linestyle="--", linewidth=1.1, label="OR = 1")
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


def save_phone_figures(summary, coefficients, destination):
    """保存三张研究二的 PNG 图。"""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": _chinese_font_family(), "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "axes.unicode_minus": False,
    }
    with mpl.rc_context(style):
        charts = {
            "phone_aspect_mentions.png": _mention_counts(summary),
            "phone_aspect_sentiment.png": _sentiment_distribution(summary),
            "phone_aspect_logistic_or.png": _phone_odds_ratios(coefficients, summary["aspect"]),
        }
        for name, chart in charts.items():
            _save_figure(chart, destination / name)
