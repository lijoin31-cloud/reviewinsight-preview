"""在共同留出文本上计算 LDA 一致性、主题区分度和跨种子稳定性。"""

import argparse
from dataclasses import dataclass
import gzip
from itertools import combinations
import json
from pathlib import Path

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


TOP_N = 15
WINDOW_SIZE = 110
TOPIC_COUNTS = (5, 8, 10, 12, 15)
SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class Candidate:
    metrics: dict
    word_probabilities: np.ndarray
    top_indices: np.ndarray
    topics: list[list[str]]
    document_probabilities: np.ndarray


def read_reference(prepared_dir):
    """留出文本保留词序和停词后、DF 筛选前的词。"""
    vocabulary_table = pd.read_csv(
        prepared_dir / "vocabulary.csv", dtype={"token": str}, keep_default_na=False,
    )
    vocabulary = vocabulary_table["token"].tolist()
    if (
        len(vocabulary) < TOP_N
        or len(set(vocabulary)) != len(vocabulary)
        or not np.array_equal(vocabulary_table["feature_index"].to_numpy(), np.arange(len(vocabulary)))
    ):
        raise ValueError("共同词表应包含按特征编号排列的唯一词。")

    holdout = pd.read_csv(prepared_dir / "holdout_ids.csv")
    holdout_ids, texts = [], []
    with gzip.open(prepared_dir / "tokenized_reviews.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            if item["partition"] == "holdout":
                holdout_ids.append(item["record_id"])
                texts.append(item["tokens"])
    if not holdout["record_id"].is_unique or holdout_ids != holdout["record_id"].tolist():
        raise ValueError("留出文本与矩阵记录编号或顺序不一致。")
    in_vocabulary_counts = holdout["n_tokens"].to_numpy()
    if not np.isfinite(in_vocabulary_counts).all() or (in_vocabulary_counts < 0).any():
        raise ValueError("留出记录的有效词数不合法。")
    return vocabulary, texts, in_vocabulary_counts > 0


def read_candidate(candidates_dir, k, seed, vocabulary, inferable):
    run_dir = candidates_dir / f"k_{k:02d}" / f"seed_{seed}"
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if (metrics["k"], metrics["seed"]) != (k, seed):
        raise ValueError(f"候选配置与目录不一致：K={k}，种子={seed}。")
    if (
        metrics["holdout_rows"] != len(inferable)
        or metrics["holdout_nonzero_rows"] != int(inferable.sum())
        or metrics["vocabulary_size"] != len(vocabulary)
    ):
        raise ValueError(f"候选的词表宽度或留出评分数量不一致：K={k}，种子={seed}。")
    if not np.isfinite(metrics["perplexity"]) or metrics["perplexity"] <= 0:
        raise ValueError(f"候选留出困惑度无效：K={k}，种子={seed}。")

    model = joblib.load(run_dir / "model.joblib")
    components = np.asarray(model.components_, dtype=float)
    if components.shape != (k, len(vocabulary)) or not np.isfinite(components).all() or (components <= 0).any():
        raise ValueError(f"主题词矩阵无效：K={k}，种子={seed}。")
    probabilities = components / components.sum(axis=1, keepdims=True)
    top_indices = np.argsort(-probabilities, axis=1, kind="stable")[:, :TOP_N]
    topics = [[vocabulary[index] for index in topic] for topic in top_indices]

    theta = np.load(run_dir / "holdout_topics.npy", allow_pickle=False)
    if theta.shape != (len(inferable), k) or not np.isnan(theta[~inferable]).all():
        raise ValueError(f"留出主题矩阵大小或零词标记不一致：K={k}，种子={seed}。")
    theta = theta[inferable]
    if not len(theta) or not np.isfinite(theta).all() or (theta < 0).any() or not np.allclose(theta.sum(axis=1), 1.0):
        raise ValueError(f"留出主题概率无效：K={k}，种子={seed}。")
    return Candidate(metrics, probabilities, top_indices, topics, theta)


def coherence_scores(candidates, vocabulary, texts):
    """一次估计所有主题关键词的共现，逐模型计算同样前 15 词的 c_v。"""
    coherence = CoherenceModel.for_topics(
        [candidate.topics for candidate in candidates],
        dictionary=Dictionary([vocabulary]), texts=texts, coherence="c_v",
        topn=TOP_N, window_size=WINDOW_SIZE, processes=1,
    )
    results = []
    for candidate in candidates:
        coherence.topics = candidate.topics
        scores = np.asarray(coherence.get_coherence_per_topic())
        if not np.isfinite(scores).all():
            k, seed = candidate.metrics["k"], candidate.metrics["seed"]
            raise ValueError(f"有主题无法计算一致性，请核查留出词覆盖：K={k}，种子={seed}。")
        results.append(scores)
    return results


def topic_distances(a, b):
    """把 SciPy 的自然对数 JS 距离换算为以 2 为底的距离。"""
    distances = cdist(a, b, metric="jensenshannon") / np.sqrt(np.log(2))
    if not np.isfinite(distances).all():
        raise ValueError("主题词分布的 Jensen–Shannon 距离出现无效值。")
    return distances


def describe_run(candidate, coherence, holdout_terms):
    """记录原始主题编号、词权重、留出文档占比及最邻近主题。"""
    identity = {"k": candidate.metrics["k"], "seed": candidate.metrics["seed"]}
    k = identity["k"]
    theta = candidate.document_probabilities
    dominant_counts = np.bincount(theta.argmax(axis=1), minlength=k)
    dominant_shares = dominant_counts / len(theta)
    mean_probability = theta.mean(axis=0)

    distances = topic_distances(candidate.word_probabilities, candidate.word_probabilities)
    pairwise = distances[np.triu_indices(k, k=1)]
    np.fill_diagonal(distances, np.inf)
    nearest = distances.argmin(axis=1)
    nearest_distance = distances[np.arange(k), nearest]

    keywords, diagnostics = [], []
    for topic, tokens in enumerate(candidate.topics):
        keywords.extend({
            **identity, "topic": topic, "rank": rank, "token": token,
            "weight": candidate.word_probabilities[topic, index],
        } for rank, (token, index) in enumerate(zip(tokens, candidate.top_indices[topic], strict=True), start=1))
        diagnostics.append({
            **identity, "topic": topic, "coherence_cv": coherence[topic],
            "holdout_mean_topic_probability": mean_probability[topic],
            "holdout_dominant_documents": dominant_counts[topic],
            "holdout_dominant_document_share": dominant_shares[topic],
            "holdout_inferable_documents": len(theta),
            "holdout_unseen_top_words": sum(token not in holdout_terms for token in tokens),
            "nearest_topic": nearest[topic], "nearest_topic_js_distance": nearest_distance[topic],
        })
    metrics = {
        **candidate.metrics, "coherence_cv": coherence.mean(),
        "intertopic_js_mean": pairwise.mean(), "intertopic_js_min": pairwise.min(),
        "smallest_dominant_document_share": dominant_shares.min(),
        "holdout_inferable_documents": len(theta),
    }
    return metrics, keywords, diagnostics


def match_runs(a, b):
    """同 K 的跨种子主题按最小总 JS 距离一对一对齐。"""
    distances = topic_distances(a.word_probabilities, b.word_probabilities)
    rows, columns = linear_sum_assignment(distances)
    matches = []
    for row, column in zip(rows, columns, strict=True):
        words_a, words_b = set(a.topics[row]), set(b.topics[column])
        distance = distances[row, column]
        matches.append({
            "k": a.metrics["k"], "seed_a": a.metrics["seed"], "topic_a": row,
            "seed_b": b.metrics["seed"], "topic_b": column,
            "js_distance": distance, "js_similarity": 1 - distance,
            "top15_jaccard": len(words_a & words_b) / len(words_a | words_b),
        })
    return matches


def summarize_by_k(runs, matches):
    run_summary = runs.groupby("k", as_index=False).agg(
        n_seeds=("seed", "size"), perplexity_mean=("perplexity", "mean"),
        perplexity_min=("perplexity", "min"), perplexity_max=("perplexity", "max"),
        coherence_mean=("coherence_cv", "mean"), coherence_min=("coherence_cv", "min"),
        coherence_max=("coherence_cv", "max"), intertopic_js_mean=("intertopic_js_mean", "mean"),
        intertopic_js_min=("intertopic_js_min", "min"),
        smallest_dominant_document_share=("smallest_dominant_document_share", "min"),
    )
    stability = matches.groupby("k", as_index=False).agg(
        stability_mean=("js_similarity", "mean"), stability_min=("js_similarity", "min"),
        matched_top15_jaccard_mean=("top15_jaccard", "mean"),
    )
    return run_summary.merge(stability, on="k", validate="one_to_one")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", required=True, type=Path)
    parser.add_argument("--candidates-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error(f"请指定新的评分输出目录，已存在 {destination}")

    vocabulary, texts, inferable = read_reference(args.prepared_dir)
    candidates_by_k = {
        k: [read_candidate(args.candidates_dir, k, seed, vocabulary, inferable) for seed in SEEDS]
        for k in TOPIC_COUNTS
    }
    candidates = [candidate for runs in candidates_by_k.values() for candidate in runs]
    coherence = coherence_scores(candidates, vocabulary, texts)
    holdout_terms = {word for text in texts for word in text}

    run_rows, keywords, diagnostics = [], [], []
    for candidate, scores in zip(candidates, coherence, strict=True):
        run, top_words, topics = describe_run(candidate, scores, holdout_terms)
        run_rows.append(run)
        keywords.extend(top_words)
        diagnostics.extend(topics)

    matches = pd.DataFrame([
        match for runs in candidates_by_k.values() for a, b in combinations(runs, 2)
        for match in match_runs(a, b)
    ])
    runs = pd.DataFrame(run_rows)
    summary = summarize_by_k(runs, matches)
    destination.mkdir(parents=True, exist_ok=False)
    for name, table in {
        "candidate_runs.csv": runs, "candidate_summary.csv": summary,
        "topic_keywords.csv": pd.DataFrame(keywords),
        "topic_diagnostics.csv": pd.DataFrame(diagnostics), "topic_matches.csv": matches,
    }.items():
        table.to_csv(destination / name, index=False, encoding="utf-8-sig", mode="x")
    with (destination / "evaluation_config.json").open("x", encoding="utf-8") as output:
        json.dump({
            "candidate_k": TOPIC_COUNTS, "random_seeds": SEEDS,
            "coherence": "c_v", "coherence_top_n": TOP_N, "coherence_window_size": WINDOW_SIZE,
            "coherence_processes": 1, "coherence_reference": "同一留出集的停用词筛选后、DF 筛选前词序列",
            "topic_index_base": 0, "alignment": "Hungarian minimum total Jensen–Shannon distance (base 2)",
            "stability": "1 - Jensen–Shannon distance",
            "holdout_documents": len(texts), "holdout_inferable_documents": int(inferable.sum()),
        }, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(f"已保存 {len(candidates)} 个候选的词与主题诊断：{destination}", flush=True)


if __name__ == "__main__":
    main()
