"""对一次网页批量识别结果计算类别关联和评论级主题回归。"""

from collections import defaultdict
from math import exp, log, sqrt
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.special import xlogy
from scipy.stats import chi2, chi2_contingency, norm


PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.statistics.stat_models import fit_logit


OUTCOMES = {"负面": 0, "正面": 1}
UNKNOWN_CATEGORY = "未知"
UNRESOLVED_TOPIC = "不确定"
MIN_EXPECTED_COUNT = 5
# 控制稠密设计矩阵、QR 分解和后续拟合在本地预览中的资源开销。
MAX_TOPIC_PREDICTORS = 128
MAX_TOPIC_DESIGN_CELLS = 2_000_000


def _binary_outcomes(results):
    human = [row.get("label") for row in results]
    if any(label not in OUTCOMES for label in human if label not in (None, "")):
        raise ValueError("人工标签只接受正面或负面。")
    complete = bool(results) and all(label in OUTCOMES for label in human)
    labels = human if complete else [row.get("sentiment") for row in results]
    if any(label not in OUTCOMES for label in labels):
        raise ValueError("整评情感预测必须为正面或负面。")
    source = "人工标签" if complete else "模型预测"
    return source, np.fromiter((OUTCOMES[label] for label in labels), dtype=np.int64)


def _category_counts(results, labels):
    counts = defaultdict(lambda: [0, 0])
    unknown = 0
    for row, label in zip(results, labels, strict=True):
        category = row.get("category")
        if not category or category == UNKNOWN_CATEGORY:
            unknown += 1
        else:
            counts[category][label] += 1
    return dict(sorted(counts.items())), unknown


def _pearson_test(table):
    if len(table) < 2:
        return None, "Pearson χ² 检验至少需要两个已知商品类别。"
    totals = table.sum(axis=0)
    if (totals == 0).any():
        return None, "已知类别的评论需同时包含正面和负面情感。"
    n_obs = int(totals.sum())
    expected = np.outer(table.sum(axis=1), totals) / n_obs
    expected_min = float(expected.min())
    if expected_min < MIN_EXPECTED_COUNT:
        return None, f"最小期望频数为 {expected_min:.2f}，低于项目采用的 5，保留类别描述统计。"
    test = chi2_contingency(table, correction=False)
    return {
        "statistic": float(test.statistic), "df": int(test.dof), "p_value": float(test.pvalue),
        "cramers_v": sqrt(test.statistic / (n_obs * min(table.shape[0] - 1, table.shape[1] - 1))),
        "expected_min": expected_min, "n_obs": n_obs,
    }, ""


def _wald_term(name, coefficient, std_error, critical):
    z = coefficient / std_error
    return {
        "term": name, "coefficient": coefficient, "std_error": std_error,
        "z_statistic": z, "p_value": float(2 * norm.sf(abs(z))), "odds_ratio": exp(coefficient),
        "or_ci_lower": exp(coefficient - critical * std_error),
        "or_ci_upper": exp(coefficient + critical * std_error),
    }


def _category_logit(counts, table):
    """仅用类别时，分类 Logit 的 MLE 与各类别观测优势有解析等价关系。"""
    if len(counts) < 2:
        return {}, "类别回归至少需要两个已知商品类别。"
    if (table == 0).any():
        return {}, "有类别只出现一种情感，普通 Logistic 回归会分离，保留类别描述统计。"

    n_obs = int(table.sum())
    totals = table.sum(axis=0)
    probabilities = table / table.sum(axis=1, keepdims=True)
    full_loglik = float(xlogy(table, probabilities).sum())
    null_loglik = float(xlogy(totals, totals / n_obs).sum())
    lr = max(0.0, 2 * (full_loglik - null_loglik))
    df = len(counts) - 1
    fit = {
        "lr_statistic": lr, "lr_df": df, "lr_p_value": float(chi2.sf(lr, df)),
        "mcfadden_r2": 1 - full_loglik / null_loglik, "n_obs": n_obs,
    }
    log_odds = {name: log(pos) - log(neg) for name, (neg, pos) in counts.items()}
    variances = {name: 1 / pos + 1 / neg for name, (neg, pos) in counts.items()}
    critical = float(norm.ppf(0.975))
    regressions = {}
    for reference in counts:
        terms = [_wald_term("截距", log_odds[reference], sqrt(variances[reference]), critical)]
        terms.extend(
            _wald_term(name, log_odds[name] - log_odds[reference], sqrt(variances[name] + variances[reference]), critical)
            for name in counts if name != reference
        )
        regressions[reference] = {"terms": terms, **fit}
    message = "请从本批已知类别中选择 OR 的参考类别。"
    smallest = int(table.min())
    if smallest < 5:
        message += f" 最小观测格数为 {smallest}，Wald 置信区间和 p 值仅供探索。"
    return regressions, message


def _topic_occurrences(results):
    occurrences = defaultdict(list)
    for index, row in enumerate(results):
        # 一个评论中同名主题即使出现多次，对应变量也只记 1。
        topics = {part.get("topic") for part in row.get("fragments", ())}
        for topic in topics - {None, "", UNRESOLVED_TOPIC}:
            occurrences[topic].append(index)
    return occurrences


def _attribute_logit(results, labels):
    if len(np.unique(labels)) < 2:
        return None, "主题回归需要整批评论同时含两种情感。"
    occurrences = _topic_occurrences(results)
    if not occurrences:
        return None, "本批没有识别出具体的片段主题。"

    positives = int(labels.sum())
    negatives = len(labels) - positives
    candidates = []
    for topic, indices in sorted(occurrences.items()):
        present_positive = int(labels[indices].sum())
        present_negative = len(indices) - present_positive
        if 0 < present_positive < positives and 0 < present_negative < negatives:
            candidates.append((topic, indices))
    sparse_count = len(occurrences) - len(candidates)
    if not candidates:
        return None, "具体主题的出现组和未出现组需各含两种情感，本批主题均不满足这一条件。"
    cells = len(results) * len(candidates)
    if len(candidates) > MAX_TOPIC_PREDICTORS or cells > MAX_TOPIC_DESIGN_CELLS:
        return None, (
            f"本批有 {len(candidates):,} 个可比较主题、{cells:,} 个评论与主题组合。"
            f"本地预览的主题回归上限为 {MAX_TOPIC_PREDICTORS:,} 个主题和 {MAX_TOPIC_DESIGN_CELLS:,} 个组合。"
            "类别统计仍可查看。"
        )

    # 中心化后用带列主元的 QR 分解去掉线性依赖，截距仍保留在实际拟合矩阵中。
    values = np.zeros((len(results), len(candidates)), dtype=float)
    for column, (_, indices) in enumerate(candidates):
        values[indices, column] = 1
    _, r, pivot = qr(values - values.mean(axis=0), mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    tolerance = np.finfo(float).eps * max(values.shape) * diagonal.max()
    rank = int(np.count_nonzero(diagonal > tolerance))
    independent = sorted(pivot[:rank])
    if not independent:
        return None, "片段主题的出现模式无法提供独立对比。"
    names = [candidates[column][0] for column in independent]
    # 数值列名与输入主题隔离，避免主题恰好和截距同名。
    design = pd.DataFrame(values[:, independent], columns=range(len(names)))
    design.insert(0, "截距", 1.0)
    details = f"按每条评论中某主题是否出现编码，纳入 {rank} 个主题。"
    if sparse_count:
        details += f" {sparse_count} 个主题因恒定或某一组只有一种情感而排除。"
    if rank < len(candidates):
        details += f" {len(candidates) - rank} 个主题因共线而排除。"
    try:
        terms, model = fit_logit(design, labels)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        return None, details + f" {error}"

    terms["term"] = ["截距", *names]
    keys = ("lr_statistic", "lr_df", "lr_p_value", "mcfadden_r2", "n_obs")
    return {"terms": terms.to_dict(orient="records"), **{key: model[key] for key in keys}}, details


def summarize_statistics(results: list[dict]) -> dict:
    """按整批统一来源取正负情感，返回描述性统计及通过诊断的推断结果。"""
    source, labels = _binary_outcomes(results)
    counts, unknown = _category_counts(results, labels)
    categories = [
        {"category": name, "total": neg + pos, "positive": pos, "negative": neg}
        for name, (neg, pos) in counts.items()
    ]
    table = np.asarray(list(counts.values()), dtype=np.int64)
    chi_square, chi_message = _pearson_test(table)
    category_regressions, category_message = _category_logit(counts, table)
    attribute_regression, attribute_message = _attribute_logit(results, labels)
    return {
        "source": source, "n_obs": len(results), "excluded_unknown_categories": unknown,
        "categories": categories, "chi_square": chi_square, "chi_square_message": chi_message,
        "category_regressions": category_regressions, "category_message": category_message,
        "attribute_regression": attribute_regression, "attribute_message": attribute_message,
    }
