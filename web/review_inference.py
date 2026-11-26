"""用已保存的本地模型分析单条或批量评论。"""

from pathlib import Path
import sys
from threading import Lock

import joblib
import numpy as np

if __package__:
    from .review_fragments import extract_review_fragments, has_explicit_praise
else:
    from review_fragments import extract_review_fragments, has_explicit_praise


SENTIMENTS = {0: "负面", 1: "正面"}
_INFERENCE_LOCK = Lock()


class ReviewAnalyzer:
    """按需加载项目模型，由多个本地请求复用。"""

    def __init__(self, project_root: Path) -> None:
        root = Path(project_root).resolve()
        self._sentiment_dir = root / "experiments" / "sentiment"

        # 分词器和向量器反序列化时使用训练阶段的原始模块名。
        source = str(root / "src")
        if source not in sys.path:
            sys.path.insert(0, source)

        self._tfidf = None
        self._roberta = None

    def _get_roberta(self):
        if self._roberta is None:
            from reviewinsight.aspect_inference import RobertaAspectPredictor

            # 既有预测器从 safetensors 加载，并强制 local_files_only。
            self._roberta = RobertaAspectPredictor(self._sentiment_dir / "roberta_base" / "model")
        return self._roberta

    def _sentiment_predictions(self, reviews, model):
        if model == "roberta":
            return [
                (SENTIMENTS[score.label], score.confidence, score.positive_score)
                for score in self._get_roberta()(reviews)
            ]

        if self._tfidf is None:
            pipeline = joblib.load(self._sentiment_dir / "tfidf_baseline" / "model.joblib")
            if list(pipeline.classes_) != [0, 1]:
                raise RuntimeError("本地 TF-IDF 模型标签不符合训练配置。")
            self._tfidf = pipeline
        probabilities = self._tfidf.predict_proba(reviews)
        if probabilities.shape != (len(reviews), 2) or not np.isfinite(probabilities).all():
            raise RuntimeError("TF-IDF 模型返回了无效的情感分数。")
        return [
            (SENTIMENTS[int(label)], float(row[label]), float(row[1]))
            for label, row in zip(probabilities.argmax(axis=1), probabilities, strict=True)
        ]

    def predict_sentiment_labels(self, reviews: list[str], model: str) -> list[str]:
        """仅对带人工标签的评论获取另一模型的整评预测。"""
        with _INFERENCE_LOCK:
            return [label for label, _, _ in self._sentiment_predictions(reviews, model)]

    def _fragment_predictions(self, reviews):
        from reviewinsight.absa import MIN_DIRECTIONAL_SCORE

        groups = [extract_review_fragments(review) for review in reviews]
        evidence = list(dict.fromkeys(
            fragment.evidence_text for group in groups for fragment in group if fragment.evaluate
        ))
        predictions = dict(zip(evidence, self._get_roberta()(evidence), strict=True)) if evidence else {}
        results = []
        for group in groups:
            rows = []
            for fragment in group:
                score = predictions.get(fragment.evidence_text) if fragment.evaluate else None
                rule = score is not None and score.label == 0 and has_explicit_praise(fragment.evidence_text)
                sentiment = "不确定"
                if rule:
                    sentiment = "正面"
                elif score is not None and score.confidence >= MIN_DIRECTIONAL_SCORE:
                    sentiment = SENTIMENTS[score.label]
                rows.append({
                    "topic": fragment.topic,
                    "evidence_text": fragment.evidence_text,
                    "sentiment": sentiment,
                    "confidence": score.confidence if score is not None and not rule else None,
                    "sentiment_source": "规则" if rule else "RoBERTa" if score is not None else None,
                })
            results.append(rows)
        return results

    def analyze(self, reviews: list[str], model: str) -> list[dict]:
        """按输入顺序返回整评情感和片段主题。"""
        if not isinstance(reviews, list) or not reviews:
            raise ValueError("请提供至少一条评论。")
        if any(not isinstance(review, str) or not review.strip() for review in reviews):
            raise ValueError("每条评论都应为非空文本。")
        if model not in ("tfidf", "roberta"):
            raise ValueError("情感模型应为 tfidf 或 roberta。")
        # 推理在进程内串行，避免并发重复加载模型。
        with _INFERENCE_LOCK:
            sentiments = self._sentiment_predictions(reviews, model)
            fragments = self._fragment_predictions(reviews)

        return [
            {
                "review": review, "sentiment": sentiment, "confidence": confidence,
                "positive_probability": positive, "fragments": fragment_rows,
            }
            for review, (sentiment, confidence, positive), fragment_rows in zip(
                reviews, sentiments, fragments, strict=True,
            )
        ]
