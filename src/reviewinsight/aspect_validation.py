"""在盲标样本上细分方面识别、极性及不确定状态表现。"""

from collections import Counter

import pandas as pd

from .aspect_evaluation import (
    POLARITIES,
    _prediction_rows,
    _read_annotations,
    _sentiment_scores,
    _set_scores,
    evaluate_absa,
    make_annotation_template,
)


KEYS = ["review_id", "aspect"]
SENTIMENT_STATES = ("正面", "负面", "不确定", "混合")
MISSED_ASPECT = "属性漏检"


def _align_pairs(gold, predicted, sample, aspects):
    """保留所有人工判断位置，分别记录人工与模型是否识别属性。"""
    aligned = make_annotation_template(sample, aspects)[KEYS].merge(
        gold.rename(columns={"sentiment": "human_sentiment"}),
        on=KEYS, how="left", validate="one_to_one",
    ).merge(
        predicted[KEYS + ["sentiment"]].rename(columns={"sentiment": "predicted_sentiment"}),
        on=KEYS, how="left", validate="one_to_one",
    )
    aligned["human_present"] = aligned["human_sentiment"].notna()
    aligned["predicted_present"] = aligned["predicted_sentiment"].notna()
    aligned[["human_sentiment", "predicted_sentiment"]] = aligned[
        ["human_sentiment", "predicted_sentiment"]
    ].fillna("")
    return aligned[KEYS + ["human_present", "human_sentiment", "predicted_present", "predicted_sentiment"]]


def _state_details(aligned):
    relevant = aligned.loc[aligned["human_present"]]
    predicted_state = relevant["predicted_sentiment"].where(relevant["predicted_present"], MISSED_ASPECT)
    counts = Counter(zip(relevant["human_sentiment"], predicted_state, strict=True))
    column_labels = [*SENTIMENT_STATES, MISSED_ASPECT]
    matrix = {
        "gold_labels": list(SENTIMENT_STATES),
        "predicted_labels": column_labels,
        "counts": [[counts[gold, pred] for pred in column_labels] for gold in SENTIMENT_STATES],
        "n_gold_present": len(relevant),
    }

    # 模型对人工未涉及属性给出的状态也计入该状态的误报。
    uncertain_and_mixed = {
        state: _set_scores(
            set(aligned.loc[aligned["human_sentiment"].eq(state), KEYS].itertuples(index=False, name=None)),
            set(aligned.loc[aligned["predicted_sentiment"].eq(state), KEYS].itertuples(index=False, name=None)),
        )
        for state in ("不确定", "混合")
    }
    return matrix, uncertain_and_mixed


def evaluate_phone_aspects(legacy_annotations, predictions, sample, aspects) -> tuple[dict, pd.DataFrame]:
    """复用总体评分并补充逐属性指标和含漏检的情感状态矩阵。"""
    metrics = evaluate_absa(legacy_annotations, predictions, sample, aspects)
    gold = _read_annotations(legacy_annotations, sample, aspects)
    rows = _prediction_rows(predictions, sample, aspects)
    predicted = rows.loc[rows["status"].ne("未命中")].copy()
    predicted["sentiment"] = predicted["sentiment"].where(predicted["status"].eq("正常识别"), predicted["status"])

    by_aspect = {}
    for aspect in aspects:
        gold_aspect = gold.loc[gold["aspect"].eq(aspect)]
        predicted_aspect = predicted.loc[predicted["aspect"].eq(aspect)]
        by_aspect[aspect] = {
            "aspect_detection": _set_scores(set(gold_aspect["review_id"]), set(predicted_aspect["review_id"])),
            "aspect_sentiment": _sentiment_scores(gold_aspect, predicted_aspect),
        }

    aligned = _align_pairs(gold, predicted, sample, aspects)
    matrix, uncertain_and_mixed = _state_details(aligned)
    metrics.update({
        "by_aspect": by_aspect,
        "sentiment_state_matrix": matrix,
        "uncertain_and_mixed": uncertain_and_mixed,
    })
    return metrics, aligned


def compare_common_clear(a_aligned, b_aligned) -> dict:
    """在两方案都给出明确标签的同一组人工正负样本上比较。"""
    combined = a_aligned.merge(
        b_aligned, on=KEYS, how="outer", suffixes=("_a", "_b"), indicator=True, validate="one_to_one",
    )
    if not (
        combined["_merge"].eq("both").all()
        and combined["human_sentiment_a"].eq(combined["human_sentiment_b"]).all()
    ):
        raise ValueError("两方案对齐的人工样本或标签不同。")

    gold_clear = combined.loc[combined["human_sentiment_a"].isin(POLARITIES)]
    common = gold_clear.loc[
        gold_clear["predicted_sentiment_a"].isin(POLARITIES) & gold_clear["predicted_sentiment_b"].isin(POLARITIES)
    ]
    gold = common[KEYS + ["human_sentiment_a"]].rename(columns={"human_sentiment_a": "sentiment"})
    schemes = {}
    for scheme in ("A", "B"):
        column = f"predicted_sentiment_{scheme.lower()}"
        predicted = common[KEYS + [column]].rename(columns={column: "sentiment"})
        schemes[scheme] = _sentiment_scores(gold, predicted)
    return {"n_common_pairs": len(common), "n_gold_clear_pairs": len(gold_clear), "schemes": schemes}
