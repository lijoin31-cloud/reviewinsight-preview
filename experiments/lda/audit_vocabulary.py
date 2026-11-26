"""生成 LDA 文本分组留出和开发集词频审查，不拟合主题模型。"""

import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reviewinsight.experiment import SEED, SPLIT_SHA256, file_sha256, write_json
from reviewinsight.tfidf import tokenize_review


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_shopping_10_cats_splits.csv"
HOLDOUT_SHARE = 0.20
MIN_DF_VALUES = (1, 2, 3, 5, 10, 20)
MAX_DF_VALUES = (0.40, 0.50, 0.80, 1.0)


def load_documents():
    """只读取审查所需的编号和正文。"""
    if file_sha256(DATA_PATH) != SPLIT_SHA256:
        raise ValueError("固定数据的摘要不一致。")
    documents = pd.read_csv(DATA_PATH, usecols=["record_id", "review"], keep_default_na=False)
    if len(documents) != 62_737 or not documents["record_id"].is_unique:
        raise ValueError("评论数量或编号与有效数据约定不一致。")
    return documents.sort_values("record_id").reset_index(drop=True)


def split_by_text(documents):
    """固定正文组，在 LDA 审查中与已有情感模型的划分分开使用。"""
    splitter = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_SHARE, random_state=SEED)
    development, holdout = next(splitter.split(documents, groups=documents["review"]))
    development_texts = set(documents.iloc[development]["review"])
    holdout_texts = set(documents.iloc[holdout]["review"])
    if development_texts & holdout_texts:
        raise ValueError("发现相同正文跨越开发集与留出集。")
    partition = documents[["record_id"]].assign(partition="development")
    partition.iloc[holdout, 1] = "holdout"
    return partition, development, {"development": len(development_texts), "holdout": len(holdout_texts)}


def count_words(tokenized):
    term_counts = Counter()
    document_counts = Counter()
    for tokens in tokenized:
        term_counts.update(tokens)
        document_counts.update(set(tokens))
    return term_counts, document_counts


def frequency_table(term_counts, document_counts, n_documents):
    return pd.DataFrame([
        {
            "token": token, "term_frequency": count, "document_frequency": document_counts[token],
            "document_share": document_counts[token] / n_documents,
            "characters": len(token), "decimal_only": token.isdecimal(),
        }
        for token, count in term_counts.items()
    ]).sort_values(["document_frequency", "term_frequency", "token"], ascending=[False, False, True])


def preview_thresholds(tokenized, term_counts, document_counts, stopword_preview):
    """计算候选阈值的影响，不固化词表，也不改写审查用分词结果。"""
    variants = [("无停用词", frozenset())]
    if stopword_preview:
        variants.append(("候选停用词", frozenset(stopword_preview)))
    configurations = [(value, 1.0) for value in MIN_DF_VALUES]
    configurations.extend((5, value) for value in MAX_DF_VALUES if value < 1.0)
    all_tokens = sum(term_counts.values())
    results = []
    for option, stopwords in variants:
        for min_df, max_df in configurations:
            retained = {
                token for token, df in document_counts.items()
                if token not in stopwords and min_df <= df <= max_df * len(tokenized)
            }
            n_words = sum(term_counts[token] for token in retained)
            zero = sum(retained.isdisjoint(tokens) for tokens in tokenized)
            results.append({
                "preview": option, "min_df": min_df, "max_df": max_df,
                "vocabulary_size": len(retained), "remaining_tokens": n_words,
                "token_retention_rate": n_words / all_tokens, "mean_tokens_per_document": n_words / len(tokenized),
                "zero_documents": zero, "zero_document_rate": zero / len(tokenized),
            })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--preview-stopword", action="append", default=[], help="仅用于测算影响的候选词，可重复传入")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error(f"请指定新的审查输出目录，已存在 {destination}")

    documents = load_documents()
    partition, development, group_counts = split_by_text(documents)
    dev_docs = documents.iloc[development]
    tokenized = [tokenize_review(text) for text in dev_docs["review"]]
    term_counts, document_counts = count_words(tokenized)
    words = frequency_table(term_counts, document_counts, len(dev_docs))
    thresholds = preview_thresholds(tokenized, term_counts, document_counts, args.preview_stopword)
    lengths = np.array([len(tokens) for tokens in tokenized])
    n_tokens = int(lengths.sum())
    zeros = dev_docs.loc[lengths == 0, ["record_id"]]
    token_quantiles = np.quantile(lengths, [.25, .5, .75])

    destination.mkdir(parents=True, exist_ok=False)
    for filename, frame in {
        "partition.csv": partition,
        "word_frequency.csv": words,
        "threshold_preview.csv": thresholds,
        "baseline_zero_documents.csv": zeros,
    }.items():
        frame.to_csv(destination / filename, index=False, encoding="utf-8-sig", mode="x", lineterminator="\r\n")
    write_json(destination / "audit.json", {
        "dataset_sha256": SPLIT_SHA256, "seed": SEED, "holdout_share_target": HOLDOUT_SHARE,
        "partition_rows": {name: int(count) for name, count in partition["partition"].value_counts().items()},
        "partition_text_groups": group_counts,
        "frequency_input": "仅开发集原文，复用 Jieba 精确分词和 HMM，保留含文字或数字的词",
        "preview_stopwords": list(dict.fromkeys(args.preview_stopword)),
        "development_vocabulary": len(words), "development_tokens": n_tokens,
        "mean_tokens_per_development_document": float(lengths.mean()),
        "tokens_quantiles_q1_median_q3": token_quantiles.tolist(),
        "documents_with_at_most_3_tokens": int(np.count_nonzero(lengths <= 3)),
        "development_zero_documents": len(zeros),
        "single_character_tokens": int(words.loc[words["characters"].eq(1), "term_frequency"].sum()),
        "decimal_only_tokens": int(words.loc[words["decimal_only"], "term_frequency"].sum()),
        "versions": {name: version(name) for name in ("pandas", "numpy", "jieba", "scikit-learn")},
    })
    print(f"开发集词频审查已保存至 {destination}")


if __name__ == "__main__":
    main()
