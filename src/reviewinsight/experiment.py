"""两种情感模型共用的固定划分和评价函数。"""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


SEED = 42
SPLIT_COUNTS = {"train": 50_189, "validation": 6_274, "test": 6_274}
SPLIT_SHA256 = "4b8d192b6bcb808b8f7a5a138cee1ee9f51a58ed4baffa217cf3a9c9e46e4b76"
LABELS = [0, 1]


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_splits(path):
    """以文件摘要锁定同一批样本及其训练、验证和测试归属。"""
    if file_sha256(path) != SPLIT_SHA256:
        raise ValueError(f"划分文件与已确认的版本不一致：{path}")
    frame = pd.read_csv(path, encoding="utf-8", keep_default_na=False)
    if frame["split"].value_counts().to_dict() != SPLIT_COUNTS:
        raise ValueError("数据划分的样本数与实验约定不一致")
    return {
        split: frame.loc[frame["split"].eq(split)].reset_index(drop=True)
        for split in SPLIT_COUNTS
    }


def evaluate_predictions(frame, predicted, positive_probabilities):
    """用正类 1 计算指标，输出带原始记录编号的逐条预测。"""
    truth = frame["label"].to_numpy()
    predicted = np.asarray(predicted)
    probabilities = np.asarray(positive_probabilities)
    if predicted.shape != truth.shape or probabilities.shape != truth.shape:
        raise ValueError("预测结果与评价数据的行数不一致")
    if not np.isin(predicted, LABELS).all():
        raise ValueError("预测标签应为 0 或 1")
    if not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("正类概率应在 0 至 1 之间")

    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", pos_label=1, zero_division=0,
    )
    metrics = {
        "n_samples": len(truth),
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=LABELS).tolist(),
        "label_order": LABELS,
    }
    predictions = frame[["record_id", "cat", "split", "label"]].rename(columns={"label": "label_true"})
    predictions = predictions.assign(label_pred=predicted, positive_probability=probabilities)
    return metrics, predictions


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
