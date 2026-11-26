"""生成属性分析盲标样本，并在独立人工标注完成后评价预测。"""

from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

from .experiment import SEED


POLARITIES = {"正面", "负面"}
MANUAL_LABELS = POLARITIES | {"未提及", "不确定", "混合"}
STATUS_NAMES = ("正常识别", "未命中", "不确定", "混合")
ANNOTATION_COLUMNS = ["review_id", "review", "aspect", "manual_evidence_text", "manual_sentiment"]


def sample_phone_test(test, size=60, seed=SEED):
    """用整评标签分层抽样，整评标签仅用于抽样。"""
    if not test["split"].eq("test").all():
        raise ValueError("盲标抽样必须使用固定测试集。")
    phone_test = test.loc[test["cat"].eq("手机")].sort_values("record_id")
    sampled, _ = train_test_split(
        phone_test, train_size=size, stratify=phone_test["label"], random_state=seed,
    )
    return sampled.reset_index(drop=True)


def make_annotation_template(sample, aspects):
    """为每条评论和每个属性留出盲标位置，空白表示尚未标注。"""
    return pd.DataFrame.from_records(
        (
            (record_id, review, aspect, "", "")
            for record_id, review in sample[["record_id", "review"]].itertuples(index=False, name=None)
            for aspect in aspects
        ),
        columns=ANNOTATION_COLUMNS,
    )


def _read_annotations(annotations, sample, aspects):
    missing = set(ANNOTATION_COLUMNS) - set(annotations.columns)
    if missing:
        raise ValueError(f"人工标注缺少字段 {sorted(missing)}。")
    expected = make_annotation_template(sample, aspects)
    keys = ["review_id", "aspect"]
    actual = annotations.loc[:, ANNOTATION_COLUMNS].copy()
    aligned = expected[keys + ["review"]].merge(
        actual, on=keys, how="outer", suffixes=("_expected", ""), validate="one_to_one", indicator=True,
    )
    if not aligned["_merge"].eq("both").all():
        raise ValueError("人工标注必须覆盖盲标文件中的所有评论与属性组合。")
    if not aligned["review"].eq(aligned["review_expected"]).all():
        raise ValueError("人工标注中的原始评论与抽样文件不一致。")

    labels = aligned["manual_sentiment"].astype("string").fillna("").str.strip()
    blanks = int(labels.eq("").sum())
    if blanks:
        raise ValueError(f"还有 {blanks} 个评论与属性组合待填写，请用「未提及」标记未涉及的属性。")
    if not labels.isin(MANUAL_LABELS).all():
        raise ValueError("人工情感应填写「正面」「负面」「不确定」「混合」或「未提及」。")
    evidence = aligned["manual_evidence_text"].astype("string").fillna("").str.strip()
    if (labels.ne("未提及") & evidence.eq("")).any():
        raise ValueError("已经识别出商品属性的人工标注应填写证据文本。")
    return aligned[keys].assign(sentiment=labels).loc[labels.ne("未提及")]


def _prediction_rows(predictions, reviews, aspects):
    fields = ["review_id", "aspect", "sentiment", "status"]
    missing = set(fields) - set(predictions.columns)
    if missing:
        raise ValueError(f"预测数据缺少字段 {sorted(missing)}。")
    review_ids = set(reviews["record_id"])
    if len(review_ids) != len(reviews) or not review_ids:
        raise ValueError("用于评价的评论编号必须唯一，且至少需要一条评论。")
    rows = predictions.loc[predictions["review_id"].isin(review_ids), fields].copy()
    if set(rows["review_id"]) != review_ids:
        raise ValueError("部分抽样评论没有预测结果或未命中记录。")
    rows[["aspect", "sentiment", "status"]] = rows[["aspect", "sentiment", "status"]].fillna("")
    if not rows["status"].isin(STATUS_NAMES).all():
        raise ValueError("预测数据中存在无效状态。")

    # 允许同一方面有多条证据，统计时只保留其相同的情感和状态结论。
    rows = rows.drop_duplicates(subset=fields)
    if rows.duplicated(subset=["review_id", "aspect"]).any():
        raise ValueError("同一评论同一属性存在多个结论，请先合并为一个状态。")
    missed = rows["status"].eq("未命中")
    if not rows.loc[missed, "aspect"].eq("").all() or not rows.loc[~missed, "aspect"].isin(aspects).all():
        raise ValueError("未命中记录须留空属性，命中记录须包含预定的属性。")
    if set(rows.loc[missed, "review_id"]) & set(rows.loc[~missed, "review_id"]):
        raise ValueError("同一评论同时出现未命中与已命中属性的记录。")
    normal = rows["status"].eq("正常识别")
    if not rows.loc[normal, "sentiment"].isin(POLARITIES).all() or not rows.loc[~normal, "sentiment"].eq("").all():
        raise ValueError("正常识别需要正负情感，其他状态的情感须留空。")
    return rows


def _rate(numerator, denominator):
    # 分母为零时用 JSON null 标记指标无定义。
    return numerator / denominator if denominator else None


def _set_scores(gold, predicted):
    true_positive = len(gold & predicted)
    false_positive = len(predicted - gold)
    false_negative = len(gold - predicted)
    return {
        "precision": _rate(true_positive, len(predicted)),
        "recall": _rate(true_positive, len(gold)),
        "f1": _rate(2 * true_positive, len(gold) + len(predicted)),
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "n_gold": len(gold),
        "n_predicted": len(predicted),
    }


def _prediction_summary(rows):
    reviews = rows["review_id"].nunique()
    detected = rows.loc[rows["status"].ne("未命中")]
    covered_reviews = detected["review_id"].nunique()
    status_counts = []
    for status in STATUS_NAMES:
        matches = rows.loc[rows["status"].eq(status)]
        status_reviews = matches["review_id"].nunique()
        aspect_count = len(matches) if status != "未命中" else None
        status_counts.append({
            "status": status,
            "n_reviews": status_reviews,
            "review_rate": _rate(status_reviews, reviews),
            "n_aspect_pairs": aspect_count,
            "aspect_pair_rate": _rate(aspect_count, len(detected)) if aspect_count is not None else None,
        })
    return {
        "n_reviews": reviews,
        "n_reviews_with_aspect": covered_reviews,
        "aspect_coverage_rate": _rate(covered_reviews, reviews),
        "n_aspect_pairs": len(detected),
        "status_counts": status_counts,
    }


def summarize_predictions(predictions, reviews, aspects):
    """统计可直接从预测获取的覆盖率和状态，适用于人工标注之前。"""
    return _prediction_summary(_prediction_rows(predictions, reviews, aspects))


def _sentiment_scores(gold, predicted):
    gold_clear = gold.loc[gold["sentiment"].isin(POLARITIES)]
    predicted_clear = predicted.loc[predicted["sentiment"].isin(POLARITIES)]
    aligned = gold_clear.merge(
        predicted_clear, on=["review_id", "aspect"], suffixes=("_gold", "_predicted"),
        validate="one_to_one",
    )
    counts = Counter(aligned[["sentiment_gold", "sentiment_predicted"]].itertuples(index=False, name=None))
    tn = counts["负面", "负面"]
    fp = counts["负面", "正面"]
    fn = counts["正面", "负面"]
    tp = counts["正面", "正面"]
    return {
        "accuracy": _rate(tp + tn, len(aligned)),
        "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn),
        "f1": _rate(2 * tp, 2 * tp + fp + fn),
        "n_scored_pairs": len(aligned),
        "n_gold_clear_pairs": len(gold_clear),
        "n_gold_clear_pairs_skipped": len(gold_clear) - len(aligned),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "label_order": ["负面", "正面"],
    }


def evaluate_absa(annotations, predictions, sample, aspects):
    """属性与端到端指标使用集合计数，情感指标限定为双方的明确极性。"""
    gold = _read_annotations(annotations, sample, aspects)
    rows = _prediction_rows(predictions, sample, aspects)
    predicted = rows.loc[rows["status"].ne("未命中")]
    keys = ["review_id", "aspect"]
    aspect_detection = _set_scores(
        set(gold[keys].itertuples(index=False, name=None)),
        set(predicted[keys].itertuples(index=False, name=None)),
    )
    triples = keys + ["sentiment"]
    gold_clear = gold.loc[gold["sentiment"].isin(POLARITIES), triples]
    predicted_clear = predicted.loc[predicted["sentiment"].isin(POLARITIES), triples]
    joint = _set_scores(
        set(gold_clear.itertuples(index=False, name=None)),
        set(predicted_clear.itertuples(index=False, name=None)),
    )
    return {
        "aspect_detection": aspect_detection,
        "aspect_sentiment": _sentiment_scores(gold, predicted),
        "joint_aspect_sentiment": joint,
        "prediction_summary": _prediction_summary(rows),
    }
