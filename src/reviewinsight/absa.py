"""组装共用属性检测、整评对照和片段情感结果。"""

from collections import defaultdict

import pandas as pd

from .aspect_inference import SentimentScores
from .aspect_rules import ASPECTS, extract_evidence


MIN_DIRECTIONAL_SCORE = 0.60
SENTIMENT_NAMES = {0: "负面", 1: "正面"}
SCOPE_A = "整条评论"
SCOPE_B = "属性证据片段"


def _score_fields(score):
    return {
        "confidence": score.confidence if score is not None else None,
        "negative_score": score.negative_score if score is not None else None,
        "positive_score": score.positive_score if score is not None else None,
    }


def _decisive(score):
    return score is not None and score.confidence >= MIN_DIRECTIONAL_SCORE


def _choose_group(candidates):
    """同一评论同一属性只计一次，保留相反证据而非投票消除。"""
    best_by_label = {}
    for evidence, score in candidates:
        if _decisive(score) and (
            score.label not in best_by_label or score.confidence > best_by_label[score.label][1].confidence
        ):
            best_by_label[score.label] = (evidence, score)

    if len(best_by_label) == 2:
        fragments = sorted((item[0] for item in best_by_label.values()), key=lambda item: item.start)
        return "混合", "", " ｜ ".join(item.text for item in fragments), None, "同一属性有相反的可判证据"
    if best_by_label:
        evidence, score = next(iter(best_by_label.values()))
        return "正常识别", SENTIMENT_NAMES[score.label], evidence.text, score, ""

    scored = [(evidence, score) for evidence, score in candidates if score is not None]
    if scored:
        evidence, score = max(scored, key=lambda item: item[1].confidence)
        return "不确定", "", evidence.text, score, "方向分数低于筛选阈值"
    evidence, _ = candidates[0]
    return "不确定", "", evidence.text, None, evidence.reason


def _review_fields(row):
    return {"review_id": row.record_id, "review": row.review, "split": row.split}


def _prediction_rows(row, evidence_list, scores, scope):
    base = {**_review_fields(row), "prediction_scope": scope}
    if not evidence_list:
        return [{
            **base, "aspect": "", "aspect_keywords": "", "evidence_text": "",
            "sentiment": "", "status": "未命中", "aspect_status": "未命中", "sentiment_status": "不适用",
            "reason": "属性词典未命中", "evidence_count": 0, **_score_fields(None),
        }]

    groups = defaultdict(list)
    for evidence, score in zip(evidence_list, scores, strict=True):
        groups[evidence.aspect].append((evidence, score))

    rows = []
    for aspect in ASPECTS:
        if aspect not in groups:
            continue
        candidates = groups[aspect]
        keywords = dict.fromkeys(word for evidence, _ in candidates for word in evidence.keywords)
        status, sentiment, text, score, reason = _choose_group(candidates)
        rows.append({
            **base, "aspect": aspect, "aspect_keywords": "；".join(keywords), "evidence_text": text,
            "sentiment": sentiment, "status": status, "aspect_status": "已命中",
            "sentiment_status": "已判定" if status == "正常识别" else status,
            "reason": reason, "evidence_count": len(candidates), **_score_fields(score),
        })
    return rows


def _cached_test_scores(phone, cached):
    """按固定原始编号和标签核对阶段二测试预测后复用。"""
    expected = phone.loc[phone["split"].eq("test"), ["record_id", "label"]]
    if expected.empty:
        return {}
    subset = cached.loc[cached["record_id"].isin(expected["record_id"])]
    joined = expected.merge(subset, on="record_id", how="left", validate="one_to_one")
    if not (
        joined["label_true"].eq(joined["label"]).all()
        and joined["cat"].eq("手机").all()
        and joined["split"].eq("test").all()
        and joined["label_pred"].isin(SENTIMENT_NAMES).all()
        and joined["positive_probability"].between(0, 1).all()
    ):
        raise ValueError("固定划分与阶段二的手机测试预测不一致")
    return {
        row.record_id: SentimentScores(int(row.label_pred), 1 - row.positive_probability, row.positive_probability)
        for row in joined.itertuples(index=False)
    }


def analyze_phone_reviews(phone, dictionary, predictor, cached_test_predictions):
    """两方案的属性集合和证据资格相同，情感模型的输入范围不同。"""
    reviews = list(phone.itertuples(index=False))
    evidence_by_id = {row.record_id: extract_evidence(row.review, dictionary) for row in reviews}
    cached = _cached_test_scores(phone, cached_test_predictions)
    eligible_a = [row for row in reviews if any(item.eligible for item in evidence_by_id[row.record_id])]
    fresh_a = [row for row in eligible_a if row.record_id not in cached]
    print(f"方案 A 整评推理 {len(fresh_a)} 条，其余复用已有测试预测或保留未决状态。", flush=True)
    whole_scores = dict(cached)
    whole_scores.update(zip(
        (row.record_id for row in fresh_a), predictor([row.review for row in fresh_a]), strict=True,
    ))

    texts = list(dict.fromkeys(
        item.text for evidence in evidence_by_id.values() for item in evidence if item.eligible
    ))
    print(f"方案 B 对 {len(texts)} 个互异的可归属证据片段推理。", flush=True)
    fragment_scores = dict(zip(texts, predictor(texts), strict=True))

    predictions_a, predictions_b, details = [], [], []
    for row in reviews:
        evidence = evidence_by_id[row.record_id]
        scores_a = [whole_scores[row.record_id] if item.eligible else None for item in evidence]
        scores_b = [fragment_scores[item.text] if item.eligible else None for item in evidence]
        predictions_a.extend(_prediction_rows(row, evidence, scores_a, SCOPE_A))
        predictions_b.extend(_prediction_rows(row, evidence, scores_b, SCOPE_B))
        for item, score in zip(evidence, scores_b, strict=True):
            details.append({
                "review_id": row.record_id, "split": row.split, "aspect": item.aspect,
                "aspect_keywords": "；".join(item.keywords), "evidence_text": item.text,
                "evidence_start": item.start, "evidence_end": item.end, "eligible": item.eligible,
                "reason": item.reason or ("方向分数低于筛选阈值" if not _decisive(score) else ""),
                "sentiment": SENTIMENT_NAMES[score.label] if _decisive(score) else "",
                **_score_fields(score),
            })

    used_cache = sum(row.record_id in cached for row in eligible_a)
    whole_details = [{
        "review_id": row.record_id, "split": row.split,
        "source": "阶段二测试预测" if row.record_id in cached else "本次整评推理",
        "model_label": SENTIMENT_NAMES[whole_scores[row.record_id].label],
        **_score_fields(whole_scores[row.record_id]),
    } for row in eligible_a]
    return (
        pd.DataFrame(predictions_a), pd.DataFrame(predictions_b),
        pd.DataFrame(details), pd.DataFrame(whole_details),
        {"a_cached_reviews": used_cache, "a_inferred_reviews": len(fresh_a), "b_distinct_fragments": len(texts)},
    )


def summarize_aspects(predictions):
    """每属性统计不同评论的提及量与明确情感比例。"""
    matched = predictions.loc[predictions["aspect_status"].eq("已命中")]
    aspects = []
    for aspect in ASPECTS:
        group = matched.loc[matched["aspect"].eq(aspect)]
        positive = int(group["sentiment"].eq("正面").sum())
        negative = int(group["sentiment"].eq("负面").sum())
        resolved = positive + negative
        aspects.append({
            "aspect": aspect, "matched_reviews": len(group), "resolved_reviews": resolved,
            "positive_count": positive, "negative_count": negative,
            "uncertain_count": int(group["status"].eq("不确定").sum()),
            "mixed_count": int(group["status"].eq("混合").sum()),
            "positive_share": positive / resolved if resolved else None,
            "negative_share": negative / resolved if resolved else None,
        })

    return pd.DataFrame(aspects)
