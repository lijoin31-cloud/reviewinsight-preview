"""验证双向折算、达标边界及统计页的二分类口径。"""

import unittest

from web.dashboard_data import distribution_contribution, summarize_batch


def _review(score, fragments, category="未知"):
    row = {
        "category": category,
        "label": None,
        "positive_probability": score,
        "sentiment": "正面" if score > 0.5 else "负面",
        "fragments": [
            {"topic": f"主题{index}", "sentiment": sentiment, "confidence": confidence, "evidence_text": "原文片段"}
            for index, (sentiment, confidence) in enumerate(fragments)
        ],
    }
    row["distribution"] = distribution_contribution(row)
    return row


class DashboardDistributionTests(unittest.TestCase):
    def test_two_polarities_and_boundary(self):
        for score in (0.08, 0.4235, 0.8217):
            with self.subTest(score=score):
                self.assertEqual(
                    _review(score, [("正面", 0.30), ("不确定", None), ("负面", 0.30)])["distribution"],
                    {"positive": 0.5, "negative": 0.5},
                )

    def test_missing_evidence_or_score(self):
        for score, fragments, expected in (
            (0.4235, [("负面", 0.90)], {"positive": 0, "negative": 1}),
            (0.60, [("正面", 0.90), ("不确定", 0.51)], {"positive": 1, "negative": 0}),
            (0.40, [("正面", 0.2999), ("负面", 0.90)], {"positive": 0, "negative": 1}),
            (0.60, [("正面", 0.90), ("负面", 0.2999)], {"positive": 1, "negative": 0}),
            (0.60, [("正面", 0.90), ("负面", None)], {"positive": 1, "negative": 0}),
        ):
            with self.subTest(score=score, fragments=fragments):
                self.assertEqual(_review(score, fragments)["distribution"], expected)

    def test_dashboard_weights_preserve_review_count_and_statistical_labels(self):
        mixed = _review(0.18, [("正面", 0.89), ("负面", 0.96)], category="水果")
        positive = _review(0.55, [("正面", 0.84)], category="水果")
        data = summarize_batch([mixed, positive], "tfidf", 0, {})
        expected = {"category": "水果", "total": 2, "positive": 1.5, "negative": 0.5}
        self.assertEqual(data["overview"]["categories"], [expected])
        self.assertEqual(data["sentiment"]["mixed_reviews"], 1)
        self.assertEqual(data["sentiment"]["positive"] + data["sentiment"]["negative"], 2)
        self.assertEqual(data["statistics"]["categories"], [{
            "category": "水果", "total": 2, "positive": 1, "negative": 1,
        }])
