"""将全量 LDA 的主题词、主导占比和分组分布绘制为中文图表。"""

from io import BytesIO

import matplotlib as mpl
from matplotlib import ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from lda_candidate_plots import BLUE, DPI, GRID, INK, MUTED, _chinese_font_family


ORANGE = "#B46443"


def _figure(title, size):
    fig = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    fig.suptitle(title, x=0.04, ha="left", fontsize=17, fontweight="bold", color=INK)
    return fig


def _axis_style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=1))


def _topic_labels(values):
    return [f"Topic {topic}" for topic in values]


def _keyword_panels(keywords):
    fig = _figure("各主题前 15 个关键词", (12, 15))
    axes = fig.subplots(nrows=4, ncols=2, sharex=True)
    limit = keywords["weight"].max() * 1.08
    for ax, (topic, group) in zip(axes.flat, keywords.groupby("topic", sort=True), strict=True):
        rank = group.sort_values("rank")
        locations = np.arange(len(rank))
        ax.barh(locations, rank["weight"], color=BLUE, height=0.67)
        ax.set_yticks(locations, rank["token"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
        ax.set_title(f"Topic {topic}", loc="left", pad=8, fontsize=12, color=INK)
        _axis_style(ax)
    fig.supxlabel("主题内词概率", color=INK, fontsize=11)
    return fig


def _dominant_shares(summary):
    summary = summary.sort_values("topic")
    fig = _figure("各主题主导的评论占比", (9.0, 5.6))
    ax = fig.subplots()
    locations = np.arange(len(summary))
    bars = ax.barh(locations, summary["dominant_share"], color=BLUE, height=0.62)
    ax.bar_label(bars, labels=[f"{share:.1%}" for share in summary["dominant_share"]], padding=5, fontsize=9)
    ax.set_yticks(locations, _topic_labels(summary["topic"]))
    ax.invert_yaxis()
    ax.set_xlim(0, summary["dominant_share"].max() * 1.19)
    ax.set_xlabel("该主题为最大概率主题的评论比例", labelpad=8)
    count = int(summary["n_inferred"].iloc[0])
    ax.set_title(f"以 {count:,} 条可推断评论为分母，每条评论计入一个主导主题", loc="left", fontsize=10, color=MUTED)
    _axis_style(ax)
    return fig


def _category_heatmap(categories):
    table = categories.pivot(index="category", columns="topic", values="mean_topic_probability")
    counts = categories.groupby("category")["n_inferred"].first().reindex(table.index)
    values = table.to_numpy()
    maximum = values.max()
    fig = _figure("商品类别的平均主题分布", (10.5, 6.7))
    ax = fig.subplots()
    image = ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=maximum)
    ax.set_xticks(np.arange(len(table.columns)), _topic_labels(table.columns))
    ax.set_yticks(np.arange(len(table.index)), [f"{name}  ·  {count:,} 条" for name, count in counts.items()])
    ax.set_xlabel("原始主题编号", labelpad=8)
    ax.set_title("每行对该类别内可推断评论的主题概率取均值", loc="left", fontsize=10, color=MUTED)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=7)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            color = "white" if value > 0.58 * maximum else INK
            ax.text(j, i, f"{value:.1%}", ha="center", va="center", fontsize=9, color=color)
    key = fig.colorbar(image, ax=ax, pad=0.02, fraction=0.045, format=ticker.PercentFormatter(1))
    key.set_label("平均主题概率", labelpad=9)
    key.outline.set_visible(False)
    return fig


def _sentiment_comparison(sentiments):
    table = sentiments.pivot(index="topic", columns="label", values="mean_topic_probability")
    counts = sentiments.groupby("label")["n_inferred"].first()
    locations = np.arange(len(table))
    fig = _figure("正负面评论的平均主题分布", (9.2, 6.0))
    ax = fig.subplots()
    ax.barh(locations - 0.18, table[1], height=0.33, label=f"正面 · {counts[1]:,} 条", color=BLUE)
    ax.barh(locations + 0.18, table[0], height=0.33, label=f"负面 · {counts[0]:,} 条", color=ORANGE)
    ax.set_yticks(locations, _topic_labels(table.index))
    ax.invert_yaxis()
    ax.set_xlim(0, table.to_numpy().max() * 1.10)
    ax.set_xlabel("组内可推断评论的平均主题概率", labelpad=8)
    ax.set_title("标签来自原语料，差异用于描述评论内容", loc="left", fontsize=10, color=MUTED)
    _axis_style(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    return fig


def render_final_figures(keywords, summary, categories, sentiments):
    """先在内存渲染四张图，确保绘图成功后再发布分析产物。"""
    style = {
        "font.family": _chinese_font_family(), "font.size": 10, "axes.unicode_minus": False,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    }
    plots = (
        ("lda_topic_keywords.png", _keyword_panels, keywords),
        ("lda_dominant_document_share.png", _dominant_shares, summary),
        ("lda_category_topic_heatmap.png", _category_heatmap, categories),
        ("lda_sentiment_topic_comparison.png", _sentiment_comparison, sentiments),
    )
    with mpl.rc_context(style):
        images = {}
        for filename, plot, table in plots:
            figure = plot(table)
            with BytesIO() as buffer:
                figure.savefig(buffer, format="png", dpi=DPI)
                images[filename] = buffer.getvalue()
            figure.clear()
    return images
