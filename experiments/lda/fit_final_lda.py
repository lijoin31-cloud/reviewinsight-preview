"""用已确认的八主题全量词频矩阵拟合 LDA，保存可追溯的文档主题概率。"""

import argparse
from collections import Counter
import gzip
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter, process_time
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from threadpoolctl import threadpool_limits

from audit_vocabulary import SEED, SPLIT_SHA256, file_sha256, load_documents, write_json
from prepare_lda import MAX_DF, MIN_DF, PARTITION_SHA256, STOPWORDS, make_vectorizer


LDA_DIR = Path(__file__).resolve().parent
TOPIC_COUNT = 8
MAX_ITER = 10
ARTIFACTS = ("lda.joblib", "vectorizer.joblib", "vocabulary.csv", "document_topics.csv", "manifest.json")


def read_prepared_tokens(prepared):
    """核验输入及全部评论编号，建模只读取停用词处理后的词序列。"""
    manifest_path = prepared / "manifest.json"
    sequence_path = prepared / "tokenized_reviews.jsonl.gz"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "dataset_sha256": SPLIT_SHA256, "partition_sha256": PARTITION_SHA256,
        "seed": SEED, "stopwords": list(STOPWORDS), "min_df": MIN_DF, "max_df": MAX_DF,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("已保存的分词配置与确认的全量拟合口径不一致。")
    if file_sha256(sequence_path) != manifest.get("token_sequence_sha256"):
        raise ValueError("已保存的分词文件摘要不一致。")

    token_lists, record_ids, partitions = [], [], Counter()
    with gzip.open(sequence_path, "rt", encoding="utf-8") as input_stream:
        for line in input_stream:
            record = json.loads(line)
            record_ids.append(record["record_id"])
            token_lists.append(record["tokens"])
            partitions[record["partition"]] += 1
    source_ids = load_documents()["record_id"].tolist()
    if record_ids != source_ids or partitions != {"development": 50_184, "holdout": 12_553}:
        raise ValueError("分词文件的编号、顺序或分区规模与固定数据不一致。")
    return record_ids, token_lists, file_sha256(manifest_path), manifest["token_sequence_sha256"]


def make_topics(record_ids, lengths, nonzero, scores):
    """按全量编号对齐主题概率，零词评论保留记录并将主题字段留空。"""
    if not np.isfinite(scores).all() or (scores < 0).any() or not np.allclose(scores.sum(axis=1), 1):
        raise ValueError("最终模型返回了无效的主题概率。")
    probabilities = np.full((len(record_ids), TOPIC_COUNT), np.nan)
    probabilities[nonzero] = scores
    topics = pd.DataFrame(probabilities, columns=[f"topic_{topic}" for topic in range(TOPIC_COUNT)])
    topics.insert(0, "n_tokens", lengths)
    topics.insert(0, "record_id", record_ids)
    dominant = pd.array([pd.NA] * len(record_ids), dtype="Int64")
    dominant[nonzero] = scores.argmax(axis=1)
    topics["dominant_topic"] = dominant
    return topics


def publish_artifacts(destination, model, vectorizer, vocabulary, topics, manifest):
    """先落盘、重读核验，再将完整的结果目录发布到指定位置。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}-{uuid4().hex}"
    if staging.resolve().parent != destination.parent.resolve():
        raise ValueError("暂存目录超出结果目录的父路径。")
    staging.mkdir()
    try:
        joblib.dump(model, staging / "lda.joblib", compress=3)
        joblib.dump(vectorizer, staging / "vectorizer.joblib", compress=3)
        vocabulary.to_csv(staging / "vocabulary.csv", index=False, encoding="utf-8-sig", mode="x")
        topics.to_csv(staging / "document_topics.csv", index=False, encoding="utf-8-sig", mode="x")
        np.testing.assert_array_equal(joblib.load(staging / "lda.joblib").components_, model.components_)
        np.testing.assert_array_equal(
            joblib.load(staging / "vectorizer.joblib").get_feature_names_out(), vocabulary["token"],
        )
        saved = pd.read_csv(staging / "document_topics.csv", encoding="utf-8-sig")
        np.testing.assert_array_equal(saved["record_id"], topics["record_id"])
        np.testing.assert_array_equal(saved["n_tokens"], topics["n_tokens"])
        np.testing.assert_allclose(
            saved.iloc[:, 2:].to_numpy(dtype=float), topics.iloc[:, 2:].to_numpy(dtype=float),
            rtol=1e-12, atol=1e-14, equal_nan=True,
        )
        manifest["artifact_sha256"] = {name: file_sha256(staging / name) for name in ARTIFACTS[:-1]}
        write_json(staging / "manifest.json", manifest)
        if destination.exists():
            raise FileExistsError(f"结果已存在，不覆盖：{destination}")
        staging.rename(destination)
    finally:
        if staging.is_dir():
            for name in ARTIFACTS:
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()


def fit_final(prepared, destination):
    record_ids, tokens, source_manifest_hash, sequence_hash = read_prepared_tokens(prepared)
    vectorizer = make_vectorizer()
    counts = vectorizer.fit_transform(tokens).tocsr()
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    nonzero = lengths > 0
    training = counts[nonzero]
    print(f"全量记录 {len(record_ids)}；拟合行 {training.shape[0]}；词表 {counts.shape[1]}。", flush=True)

    model = LatentDirichletAllocation(
        n_components=TOPIC_COUNT, learning_method="batch", max_iter=MAX_ITER,
        max_doc_update_iter=100, mean_change_tol=0.001, evaluate_every=-1,
        n_jobs=1, random_state=SEED, verbose=1,
    )
    with threadpool_limits(limits=1):
        start, cpu = perf_counter(), process_time()
        model.fit(training)
        fit_seconds, fit_cpu_seconds = perf_counter() - start, process_time() - cpu
        start = perf_counter()
        scores = model.transform(training)
        transform_seconds = perf_counter() - start
    if not np.isfinite(model.components_).all() or (model.components_ <= 0).any():
        raise ValueError("最终模型返回了无效的主题词权重。")

    vocabulary = pd.DataFrame({
        "feature_index": np.arange(counts.shape[1]), "token": vectorizer.get_feature_names_out(),
        "document_frequency": counts.getnnz(axis=0),
    })
    topics = make_topics(record_ids, lengths, nonzero, scores)
    manifest = {
        "dataset_sha256": SPLIT_SHA256, "prepared_manifest_sha256": source_manifest_hash,
        "token_sequence_sha256": sequence_hash, "k": TOPIC_COUNT, "seed": SEED,
        "stopwords": list(STOPWORDS), "min_df": MIN_DF, "max_df": MAX_DF,
        "vocabulary_source": "all prepared comments", "matrix_shape": list(counts.shape),
        "nonzero_entries": int(counts.nnz), "tokens_in_vocabulary": int(lengths.sum()),
        "tokens_after_stopwords": sum(map(len, tokens)), "fit_rows": int(nonzero.sum()),
        "zero_document_ids": [record_id for record_id, valid in zip(record_ids, nonzero, strict=True) if not valid],
        "learning_method": "batch", "n_iter": int(model.n_iter_), "n_jobs": 1, "threadpool_limit": 1,
        "document_topic_prior": float(model.doc_topic_prior_), "topic_word_prior": float(model.topic_word_prior_),
        "fit_seconds": fit_seconds, "fit_cpu_seconds": fit_cpu_seconds, "transform_seconds": transform_seconds,
        "versions": {name: version(name) for name in ("pandas", "numpy", "scipy", "scikit-learn", "joblib", "jieba")},
    }
    publish_artifacts(destination, model, vectorizer, vocabulary, topics, manifest)
    print(f"已保存并核验：{destination}；拟合 {fit_seconds:.2f} 秒；推断 {transform_seconds:.2f} 秒。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=LDA_DIR / "prepared")
    parser.add_argument("--output-dir", type=Path, default=LDA_DIR / "final_model")
    args = parser.parse_args()
    target = args.output_dir.resolve()
    if target.exists():
        parser.error(f"结果目录已存在，请指定新路径：{target}")
    fit_final(args.prepared_dir.resolve(), target)


if __name__ == "__main__":
    main()
