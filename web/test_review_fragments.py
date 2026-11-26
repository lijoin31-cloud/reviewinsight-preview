"""片段切分和尺寸指代的回归检查。"""

import unittest

from web.review_fragments import ReviewFragment, extract_review_fragments


class ReviewFragmentTests(unittest.TestCase):
    def test_freshness_and_elliptical_fruit_size(self):
        for review, first in (
            ("这个水果很新鲜，但是有点小", "这个水果很新鲜"),
            ("苹果很新鲜，就是有点小", "苹果很新鲜"),
            ("梨子不太新鲜，可是有点大", "梨子不太新鲜"),
        ):
            with self.subTest(review=review):
                self.assertEqual(extract_review_fragments(review), [
                    ReviewFragment("新鲜度", first, True),
                    ReviewFragment("果实大小", review[-3:], True),
                ])

    def test_size_keeps_competing_or_unknown_subject(self):
        for review, topic in (
            ("水果很新鲜，但是包装有点小", "包装"),
            ("水果很新鲜，但是份量有点小", "份量"),
            ("这个水果的包装很结实，但是有点小", "不确定"),
            ("这个很新鲜，但是有点小", "不确定"),
            ("这款摄像机成像不错，但有点小巧", "不确定"),
        ):
            with self.subTest(review=review):
                fragments = extract_review_fragments(review)
                self.assertEqual(len(fragments), 2)
                self.assertEqual(fragments[-1].topic, topic)

    def test_size_followed_by_qualifier_preserves_context(self):
        fragments = extract_review_fragments("这个水果很新鲜，但是有点小，刚好一口一个")
        self.assertEqual(fragments[-1], ReviewFragment("果实大小", "有点小，刚好一口一个", True))

    def test_existing_clothing_example(self):
        self.assertEqual(extract_review_fragments("这个衣服布料很舒服，但是有点小"), [
            ReviewFragment("布料", "这个衣服布料很舒服", True),
            ReviewFragment("尺码", "有点小", True),
        ])
