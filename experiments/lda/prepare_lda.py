"""按已批准的分词规则生成统一 LDA 候选试验的词频数据。"""

import argparse
import gzip
from importlib.metadata import version
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import CountVectorizer

from audit_vocabulary import PROJECT_ROOT, SEED, SPLIT_SHA256, file_sha256, load_documents, tokenize_review, write_json


STOPWORDS = ("的", "了", "是", "我", "在", "和", "这", "一个", "这个")
MIN_DF = 5
MAX_DF = 1.0
PILOT = Path(__file__).resolve().parent / "vocabulary_audit"
PARTITION_PATH = PILOT / "partition.csv"
PARTITION_SHA256 = "d867736a52459b7b9e607d822c3d2a804605eabe160d36a064295f7baad3bef3"
PARTITIONS = ("development", "holdout")


def identity_tokens(tokens):
    """CountVectorizer 直接接收已经切分的词，保留单字。"""
    return tokens


def make_vectorizer():
    return CountVectorizer(analyzer=identity_tokens, min_df=MIN_DF, max_df=MAX_DF, dtype=np.int32)


def prepare_documents():
    if file_sha256(PARTITION_PATH) != PARTITION_SHA256:
        raise ValueError("LDA 的已审查分组清单摘要不一致。")
    documents = load_documents()
    partitions = pd.read_csv(PARTITION_PATH, keep_default_na=False)
    joined = documents.merge(partitions, on="record_id", how="outer", indicator=True, validate="one_to_one")
    if not joined["_merge"].eq("both").all() or joined["partition"].value_counts().to_dict() != {
        "development": 50_184, "holdout": 12_553,
    }:
        raise ValueError("LDA 分区与已核验的评论编号或规模不一致。")
    if joined.groupby("review", sort=False)["partition"].nunique().gt(1).any():
        raise ValueError("同文评论跨越 LDA 开发与留出集。")
    stopwords = frozenset(STOPWORDS)
    joined["tokens"] = [
        [token for token in tokenize_review(review) if token not in stopwords]
        for review in joined["review"]
    ]
    return joined[["record_id", "partition", "tokens"]]


def _write_tokens(documents, path):
    # 保留停词处理后的原词序，便于可复现的滑动窗口一致性计算。
    with path.open("xb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as output:
                for record_id, partition, tokens in documents.itertuples(index=False, name=None):
                    output.write(json.dumps({
                        "record_id": record_id, "partition": partition, "tokens": tokens,
                    }, ensure_ascii=False, separators=(",", ":")) + "\n")


def save_preparation(destination):
    documents = prepare_documents()
    by_partition = {group: documents.loc[documents["partition"].eq(group)] for group in PARTITIONS}
    vectorizer = make_vectorizer()
    development = vectorizer.fit_transform(by_partition["development"]["tokens"])
    holdout = vectorizer.transform(by_partition["holdout"]["tokens"])
    matrices = {"development": development, "holdout": holdout}
    feature_names = vectorizer.get_feature_names_out()
    document_frequency = development.getnnz(axis=0)
    lengths = {group: np.asarray(matrix.sum(axis=1)).ravel() for group, matrix in matrices.items()}

    # 将实际 CountVectorizer 输出与已经报告给用户的开发集试算逐项核对。
    if (len(feature_names), int(development.sum()), int(np.count_nonzero(lengths["development"] == 0))) != (
        13_961, 1_243_996, 12,
    ):
        raise ValueError("开发词表、词元数或零词数与已确认的词频试算不一致。")

    destination.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({
        "feature_index": np.arange(len(feature_names)), "token": feature_names,
        "document_frequency": document_frequency,
    }).to_csv(destination / "vocabulary.csv", index=False, encoding="utf-8-sig", mode="x")
    _write_tokens(documents, destination / "tokenized_reviews.jsonl.gz")
    for group, matrix in matrices.items():
        save_npz(destination / f"{group}.npz", matrix.tocsr())
        by_partition[group][["record_id"]].assign(n_tokens=lengths[group]).to_csv(
            destination / f"{group}_ids.csv", index=False, encoding="utf-8-sig", mode="x",
        )

    write_json(destination / "manifest.json", {
        "dataset_sha256": SPLIT_SHA256, "partition_sha256": PARTITION_SHA256, "seed": SEED,
        "stopwords": list(STOPWORDS), "min_df": MIN_DF, "max_df": MAX_DF,
        "vocabulary_source": "development only", "token_sequence": "Jieba 切词后排除停用词，保留原词序",
        "partitions": {
            group: {
                "shape": list(matrix.shape), "nonzero_entries": int(matrix.nnz),
                "tokens_in_vocabulary": int(lengths[group].sum()),
                "tokens_after_stopwords": sum(map(len, by_partition[group]["tokens"])),
                "zero_documents": int(np.count_nonzero(lengths[group] == 0)),
                "matrix_sha256": file_sha256(destination / f"{group}.npz"),
                "ids_sha256": file_sha256(destination / f"{group}_ids.csv"),
            } for group, matrix in matrices.items()
        },
        "vocabulary_sha256": file_sha256(destination / "vocabulary.csv"),
        "token_sequence_sha256": file_sha256(destination / "tokenized_reviews.jsonl.gz"),
        "versions": {name: version(name) for name in ("pandas", "numpy", "scipy", "scikit-learn", "jieba")},
    })
    print(f"LDA 候选试验数据已保存至 {destination}")
    for group, matrix in matrices.items():
        print(f"{group}: {matrix.shape}; 零词评论={np.count_nonzero(lengths[group] == 0)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    destination = parser.parse_args().output_dir.resolve()
    if destination.exists():
        parser.error(f"请使用新的准备输出目录，已存在 {destination}")
    save_preparation(destination)


if __name__ == "__main__":
    main()
