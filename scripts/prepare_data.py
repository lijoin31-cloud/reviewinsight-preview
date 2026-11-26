"""从原始压缩包生成 ReviewInsight 的固定共用划分。"""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "online_shopping_10_cats.zip"
SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "online_shopping_10_cats_splits.csv"
SPLIT_NAMES = ["train", "validation", "test"]


def load_reviews():
    """筛选分析样本，并保留原 CSV 中的记录编号。"""
    raw = pd.read_csv(RAW_PATH, compression="zip", encoding="utf-8", keep_default_na=False)
    if list(raw.columns) != ["cat", "label", "review"]:
        raise ValueError("原始数据的字段应为 cat、label、review")
    if not raw["label"].isin([0, 1]).all() or raw["cat"].str.strip().eq("").any():
        raise ValueError("原始数据含有无效的情感标签或类别")

    raw.insert(0, "record_id", raw.index + 1)
    nonempty = raw.loc[raw["review"].str.strip().ne("")]
    label_counts = nonempty.groupby("review", sort=False)["label"].nunique()
    conflicts = label_counts.index[label_counts.gt(1)]
    reviews = nonempty.loc[~nonempty["review"].isin(conflicts)].reset_index(drop=True)

    print(f"原始评论 {len(raw):,} 条，排除空评论 {len(raw) - len(nonempty):,} 条。")
    print(f"排除标签冲突 {len(conflicts):,} 组、{len(nonempty) - len(reviews):,} 条。")
    return reviews


def assign_splits(reviews):
    """联合分层并按正文分组，将第 2、3 折分别用作验证集和测试集。"""
    strata = reviews["cat"].str.cat(reviews["label"].astype(str), sep="|")
    groups = reviews["review"]
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    fold_splits = {1: "validation", 2: "test"}
    assignments = np.full(len(reviews), "train", dtype=object)
    for fold, (_, indices) in enumerate(splitter.split(reviews, strata, groups)):
        assignments[indices] = fold_splits.get(fold, "train")

    assigned = reviews.assign(split=assignments)
    if assigned.groupby("review", sort=False)["split"].nunique().gt(1).any():
        raise ValueError("同一正文出现在多个集合中")
    counts = pd.crosstab([assigned["cat"], assigned["label"]], assigned["split"])
    if counts.reindex(columns=SPLIT_NAMES, fill_value=0).eq(0).any().any():
        raise ValueError("有集合缺少商品类别与情感标签的组合")
    return assigned


def save_splits(reviews):
    """写完 CSV 后再发布结果，以独占方式保留已保存的划分。"""
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    staged = NamedTemporaryFile(
        dir=SPLIT_PATH.parent, suffix=".tmp", mode="w", encoding="utf-8",
        newline="", delete=False,
    )
    temp_path = Path(staged.name)
    try:
        with staged:
            reviews.to_csv(staged, index=False, lineterminator="\r\n")
        os.link(temp_path, SPLIT_PATH)
    finally:
        temp_path.unlink()


def main():
    if SPLIT_PATH.exists():
        raise SystemExit(f"固定划分文件已存在：{SPLIT_PATH}")

    assigned = assign_splits(load_reviews())
    save_splits(assigned)
    counts = pd.crosstab(assigned["split"], assigned["label"]).reindex(SPLIT_NAMES)
    counts["total"] = counts.sum(axis=1)
    print(counts.to_string())
    print(f"保存共用划分：{SPLIT_PATH}")


if __name__ == "__main__":
    main()
