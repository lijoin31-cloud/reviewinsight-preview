"""聚合当前提交批次的中文评论分析结果。"""

from collections import Counter, defaultdict

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

if __package__:
    from .batch_statistics import summarize_statistics
else:
    from batch_statistics import summarize_statistics


FRAGMENT_LABELS = {"正面": "positive", "负面": "negative", "不确定": "uncertain"}
DISTRIBUTION_MIN_FRAGMENT_SCORE = 0.30


def distribution_contribution(result: dict) -> dict[str, float]:
    """片段中各有一个正面和负面得分达标时，均分该条评论。"""
    eligible_sentiments = {
        fragment["sentiment"]
        for fragment in result["fragments"]
        if fragment.get("confidence") is not None
        and fragment["confidence"] >= DISTRIBUTION_MIN_FRAGMENT_SCORE
    }
    if {"正面", "负面"} <= eligible_sentiments:
        return {"positive": 0.5, "negative": 0.5}
    return {
        "positive": int(result["sentiment"] == "正面"),
        "negative": int(result["sentiment"] == "负面"),
    }


def _metrics(actual: list[str], predictions: list[str]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predictions, average="binary", pos_label="正面", zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "n_samples": len(actual),
        "confusion_matrix": confusion_matrix(actual, predictions, labels=["负面", "正面"]).tolist(),
    }


def _sentiment_summary(results: list[dict], model: str, comparison: dict[str, list[str]]) -> dict:
    labeled = [row for row in results if row["label"] is not None]
    comparisons = {}
    if labeled:
        actual = [row["label"] for row in labeled]
        comparisons = {
            name: _metrics(actual, predicted)
            for name, predicted in {model: [row["sentiment"] for row in labeled], **comparison}.items()
        }
    return {
        "positive": sum(row["distribution"]["positive"] for row in results),
        "negative": sum(row["distribution"]["negative"] for row in results),
        "mixed_reviews": sum(row["distribution"]["positive"] == 0.5 for row in results),
        "n_labeled": len(labeled),
        "metrics": comparisons.get(model),
        "comparisons": comparisons,
    }


def _category_summary(results: list[dict]) -> list[dict]:
    categories = defaultdict(Counter)
    for row in results:
        counts = categories[row["category"]]
        counts.update(row["distribution"])
        counts["total"] += 1
    return [
        {"category": category, "total": counts["total"], "positive": counts["positive"], "negative": counts["negative"]}
        for category, counts in sorted(
            categories.items(), key=lambda item: (-item[1]["total"], item[0]),
        )
    ]


def _attribute_summary(results: list[dict]) -> dict:
    by_topic = {}
    detected_reviews = total_fragments = unclear_topics = 0
    for review in results:
        seen = set()
        for fragment in review["fragments"]:
            total_fragments += 1
            topic = fragment["topic"]
            if topic == "不确定":
                unclear_topics += 1
                continue

            sentiment = fragment["sentiment"]
            field = FRAGMENT_LABELS[sentiment]
            if topic not in by_topic:
                by_topic[topic] = {
                    "topic": topic, "mentions": 0, "review_count": 0,
                    "positive": 0, "negative": 0, "uncertain": 0, "examples": [],
                }
            entry = by_topic[topic]
            entry["mentions"] += 1
            entry[field] += 1
            if entry[field] == 1:
                entry["examples"].append({"evidence_text": fragment["evidence_text"], "sentiment": sentiment})
            if topic not in seen:
                entry["review_count"] += 1
                seen.add(topic)
        detected_reviews += bool(seen)
    return {
        "topics": sorted(by_topic.values(), key=lambda entry: (-entry["mentions"], entry["topic"])),
        "detected_reviews": detected_reviews,
        "total_fragments": total_fragments,
        "unclear_topics": unclear_topics,
    }


def summarize_batch(results: list[dict], model: str, skipped: int, comparison: dict[str, list[str]]) -> dict:
    """总览和情感页汇总折算数，统计检验与模型评价保留二分类标签。"""
    sentiment = _sentiment_summary(results, model, comparison)
    categories = _category_summary(results)
    known = [row for row in categories if row["category"] != "未知"]
    return {
        "overview": {
            "total": len(results), "skipped": skipped, "model": model,
            "positive": sentiment["positive"], "negative": sentiment["negative"],
            "n_labeled": sentiment["n_labeled"], "categories": categories,
            "known_category_count": len(known), "categorized_reviews": sum(row["total"] for row in known),
        },
        "sentiment": sentiment,
        "attributes": _attribute_summary(results),
        "statistics": summarize_statistics(results),
    }
