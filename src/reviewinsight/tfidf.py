"""使用 Jieba 词级 TF-IDF 和 Logistic 回归训练情感分类基线。"""

from pathlib import Path
from time import perf_counter

import jieba
import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .experiment import SEED, evaluate_predictions, write_json


C_CANDIDATES = (0.3, 1.0, 3.0)
MIN_DOCUMENT_FREQUENCY = 2
MAX_ITERATIONS = 1000
IMPORTANT_TERMS_PER_LABEL = 25

_TOKENIZER = jieba.Tokenizer()
_TOKENIZER.cache_file = "reviewinsight-jieba.cache"


def tokenize_review(text: str) -> list[str]:
    """精确切词，保留单字词、否定词和含字母或数字的词。"""
    return [
        token
        for token in _TOKENIZER.cut(text, cut_all=False, HMM=True)
        if any(character.isalnum() for character in token)
    ]


def _evaluate(model, features, frame):
    probabilities = model.predict_proba(features)[:, 1]
    return evaluate_predictions(frame, model.predict(features), probabilities)


def _save_important_terms(vectorizer, model, path: Path) -> None:
    terms = pd.DataFrame({
        "token": vectorizer.get_feature_names_out(),
        "coefficient": model.coef_[0],
    })
    negative = terms.loc[terms["coefficient"].lt(0)].nsmallest(
        IMPORTANT_TERMS_PER_LABEL, "coefficient"
    )
    positive = terms.loc[terms["coefficient"].gt(0)].nlargest(
        IMPORTANT_TERMS_PER_LABEL, "coefficient"
    )
    ranked = pd.concat([
        negative.assign(associated_label=0),
        positive.assign(associated_label=1),
    ])
    ranked.to_csv(path, index=False)


def train_tfidf(splits: dict[str, pd.DataFrame], run_dir: Path) -> dict:
    """在训练集拟合词表和分类器，在验证集选 C，最后评估一次测试集。"""
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    training_started = perf_counter()
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_review,
        token_pattern=None,
        ngram_range=(1, 1),
        min_df=MIN_DOCUMENT_FREQUENCY,
        lowercase=True,
        sublinear_tf=True,
        norm="l2",
    )
    train_features = vectorizer.fit_transform(train["review"])
    vectorizer_fit_seconds = perf_counter() - training_started
    validation_features = vectorizer.transform(validation["review"])

    history = []
    best_f1 = -1.0
    for regularization in C_CANDIDATES:
        model = LogisticRegression(
            C=regularization,
            solver="liblinear",
            max_iter=MAX_ITERATIONS,
            random_state=SEED,
        )
        fit_started = perf_counter()
        model.fit(train_features, train["label"])
        fit_seconds = perf_counter() - fit_started
        metrics, predictions = _evaluate(model, validation_features, validation)
        history.append({
            "C": regularization,
            "fit_seconds": fit_seconds,
            "n_iterations": int(model.n_iter_[0]),
            **{name: metrics[name] for name in ("accuracy", "precision", "recall", "f1")},
        })
        # C 从小到大遍历，验证 F1 并列时保留正则化更强的模型。
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            selected_model = model
            selected_validation_metrics = metrics
            selected_validation_predictions = predictions

    training_seconds = perf_counter() - training_started
    test_started = perf_counter()
    test_features = vectorizer.transform(test["review"])
    test_metrics, test_predictions = _evaluate(selected_model, test_features, test)
    test_seconds = perf_counter() - test_started

    pipeline = Pipeline([("tfidf", vectorizer), ("logistic_regression", selected_model)])
    joblib.dump(pipeline, run_dir / "model.joblib", compress=3)
    pd.DataFrame(history).to_csv(run_dir / "validation_history.csv", index=False)
    selected_validation_predictions.to_csv(run_dir / "validation_predictions.csv", index=False)
    test_predictions.to_csv(run_dir / "test_predictions.csv", index=False)
    write_json(run_dir / "validation_metrics.json", selected_validation_metrics)
    write_json(run_dir / "test_metrics.json", test_metrics)
    _save_important_terms(vectorizer, selected_model, run_dir / "important_terms.csv")

    write_json(run_dir / "config.json", {
        "model": "jieba_word_tfidf_logistic_regression",
        "random_seed": SEED,
        "label_order": [0, 1],
        "positive_label": 1,
        "split_counts": {name: len(frame) for name, frame in splits.items()},
        "vectorizer": {
            "tokenizer": "jieba 精确模式，启用 HMM，保留含字母或数字的词",
            "ngram_range": [1, 1],
            "min_df": MIN_DOCUMENT_FREQUENCY,
            "lowercase": True,
            "sublinear_tf": True,
            "smooth_idf": True,
            "norm": "l2",
            "n_features": train_features.shape[1],
        },
        "classifier": {
            "solver": "liblinear",
            "max_iter": MAX_ITERATIONS,
            "C_candidates": list(C_CANDIDATES),
            "selected_C": selected_model.C,
            "selection_metric": "validation_f1_positive_label_1",
            "selection_tiebreak": "smaller_C",
        },
        "timing": {
            "training_seconds": training_seconds,
            "training_scope": "TF-IDF 拟合、验证集向量化、候选模型拟合与验证评价",
            "vectorizer_fit_seconds": vectorizer_fit_seconds,
            "final_test_seconds": test_seconds,
        },
        "device": "cpu",
        "gpu_memory_peak_allocated_bytes": None,
        "gpu_memory_peak_reserved_bytes": None,
        "package_versions": {"jieba": jieba.__version__, "scikit-learn": sklearn.__version__},
    })
    return test_metrics
