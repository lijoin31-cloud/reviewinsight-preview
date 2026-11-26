"""核验全量 LDA 输出并计算主题、商品类别和整评标签的描述性统计。"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from final_plots import render_final_figures


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reviewinsight.experiment import SPLIT_SHA256, file_sha256, write_json


LDA_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_shopping_10_cats_splits.csv"
TOPICS = tuple(range(8))
PROBABILITY_COLUMNS = [f"topic_{topic}" for topic in TOPICS]
KEYWORDS_PER_TOPIC = 15
REPRESENTATIVES_PER_TOPIC = 5
MIN_TOKENS = 15
MIN_CHARACTERS = 35
MIN_DISTINCT_SHARE = 0.38
MAX_TOKEN_SHARE = 0.24
MAX_EXCERPT_CHARACTERS = 240
CONTACT_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
LABEL_NAMES = {0: "负面", 1: "正面"}


def read_inputs(model_dir, prepared_dir):
    """检查全量拟合的输入与产物摘要，并用编号连接事后分析标签。"""
    final_manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    if final_manifest["dataset_sha256"] != SPLIT_SHA256 or file_sha256(DATA_PATH) != SPLIT_SHA256:
        raise ValueError("全量模型与固定数据的摘要不一致。")
    if file_sha256(prepared_dir / "manifest.json") != final_manifest["prepared_manifest_sha256"]:
        raise ValueError("分词准备清单与全量拟合记录不一致。")
    sequence = prepared_dir / "tokenized_reviews.jsonl.gz"
    if file_sha256(sequence) != final_manifest["token_sequence_sha256"]:
        raise ValueError("分词序列与全量拟合记录不一致。")
    for filename in ("lda.joblib", "vocabulary.csv", "document_topics.csv"):
        if file_sha256(model_dir / filename) != final_manifest["artifact_sha256"][filename]:
            raise ValueError(f"全量模型产物校验失败 {filename}。")

    source = pd.read_csv(DATA_PATH, usecols=["record_id", "review", "cat", "label"], keep_default_na=False)
    predictions = pd.read_csv(model_dir / "document_topics.csv")
    required_columns = {"record_id", "n_tokens", "dominant_topic", *PROBABILITY_COLUMNS}
    if not required_columns.issubset(predictions.columns):
        raise ValueError("评论主题概率表缺少必要字段。")
    keyed = source.merge(predictions, on="record_id", how="outer", indicator=True, validate="one_to_one")
    if len(keyed) != 62_737 or not keyed["_merge"].eq("both").all():
        raise ValueError("全量主题概率的评论编号与固定数据不一致。")
    if set(keyed["label"]) != {0, 1} or keyed["cat"].nunique() != 10 or keyed["cat"].eq("").any():
        raise ValueError("原始二元整评标签或十个商品类别未完整对齐。")

    vocabulary = pd.read_csv(model_dir / "vocabulary.csv", keep_default_na=False)
    model = joblib.load(model_dir / "lda.joblib")
    return keyed.drop(columns="_merge"), vocabulary, model, sequence


def inferred_documents(documents):
    """核对词元量、概率行和主导主题，保留单独的不可推断记录。"""
    lengths = documents["n_tokens"].to_numpy()
    if not np.isfinite(lengths).all() or (lengths < 0).any() or (lengths % 1 != 0).any():
        raise ValueError("评论的入表词元量无效。")
    has_tokens = lengths > 0
    theta = documents[PROBABILITY_COLUMNS].to_numpy(dtype=float)
    if not np.isnan(theta[~has_tokens]).all() or not documents.loc[~has_tokens, "dominant_topic"].isna().all():
        raise ValueError("零词评论应保留空白主题概率和空白主导主题。")
    nonzero = theta[has_tokens]
    dominant = documents.loc[has_tokens, "dominant_topic"]
    if (
        not len(nonzero) or not np.isfinite(nonzero).all() or (nonzero < 0).any()
        or not np.allclose(nonzero.sum(axis=1), 1, atol=1e-7, rtol=0)
        or not dominant.isin(TOPICS).all()
    ):
        raise ValueError("存在不完整的评论主题概率。")
    indices = dominant.to_numpy(dtype=int)
    if not np.allclose(nonzero[np.arange(len(nonzero)), indices], nonzero.max(axis=1), atol=1e-7, rtol=0):
        raise ValueError("评论的主导主题与最大主题概率不一致。")
    return has_tokens


def topic_keywords(model, vocabulary):
    """对每个主题的 components_ 单独归一化，按概率保存前 15 词。"""
    if not np.array_equal(vocabulary["feature_index"].to_numpy(), np.arange(len(vocabulary))):
        raise ValueError("词表的特征编号应为连续整数。")
    if vocabulary["token"].duplicated().any():
        raise ValueError("全量词表中包含重复词。")
    weights = np.asarray(model.components_, dtype=float)
    if weights.shape != (len(TOPICS), len(vocabulary)) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("主题词矩阵无法与 K=8 及全量词表对齐。")
    weights /= weights.sum(axis=1, keepdims=True)
    rows = []
    for topic, probabilities in zip(TOPICS, weights, strict=True):
        order = np.argsort(-probabilities, kind="stable")[:KEYWORDS_PER_TOPIC]
        for rank, index in enumerate(order, start=1):
            term = vocabulary.iloc[index]
            rows.append({
                "topic": topic, "rank": rank, "token": term["token"],
                "weight": probabilities[index], "document_frequency": term["document_frequency"],
            })
    return pd.DataFrame(rows)


def describe_group(documents):
    """分别计算概率均值与硬指派占比，并公开可推断分母。"""
    usable = documents.loc[documents["n_tokens"].gt(0)]
    n_inferred = len(usable)
    if not n_inferred:
        raise ValueError("某个统计组没有可推断评论。")
    mean = usable[PROBABILITY_COLUMNS].mean().to_numpy()
    dominant = np.bincount(usable["dominant_topic"].to_numpy(dtype=int), minlength=len(TOPICS))
    return pd.DataFrame({
        "topic": TOPICS, "n_documents": len(documents), "n_inferred": n_inferred,
        "n_zero_words": len(documents) - n_inferred, "mean_topic_probability": mean,
        "dominant_count": dominant, "dominant_share": dominant / n_inferred,
        "largest_mean_probability": mean == mean.max(), "largest_dominant_share": dominant == dominant.max(),
    })


def group_topics(documents, group_column, heading):
    groups = []
    for name, group in documents.groupby(group_column, sort=True):
        summary = describe_group(group)
        summary.insert(0, heading, name)
        if heading == "label":
            summary.insert(1, "sentiment", LABEL_NAMES[name])
        groups.append(summary)
    return pd.concat(groups, ignore_index=True)


def sentiment_differences(sentiments):
    table = pd.DataFrame({"topic": TOPICS})
    for label, name in ((0, "negative"), (1, "positive")):
        subset = sentiments.loc[sentiments["label"].eq(label)].set_index("topic").loc[list(TOPICS)]
        for field in ("n_documents", "n_inferred", "mean_topic_probability", "dominant_share"):
            table[f"{name}_{field}"] = subset[field].to_numpy()
    for field in ("mean_topic_probability", "dominant_share"):
        table[f"{field}_positive_minus_negative_pp"] = 100 * (table[f"positive_{field}"] - table[f"negative_{field}"])
    return table


def category_distances(categories):
    """用以 2 为底的 Jensen–Shannon 距离描述类别间分布差异。"""
    table = categories.pivot(index="category", columns="topic", values="mean_topic_probability")
    values = table.to_numpy()
    distances = [[jensenshannon(left, right, base=2) for right in values] for left in values]
    return pd.DataFrame(distances, index=table.index, columns=table.index)


def lexical_profiles(sequence, n_tokens_by_id, vocabulary):
    """复算全量入表词数，并记录高概率评论的词汇多样性。"""
    profiles = {}
    seen = set()
    with gzip.open(sequence, "rt", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            record_id = row["record_id"]
            if record_id in seen or record_id not in n_tokens_by_id:
                raise ValueError("分词序列存在重复或未知评论编号。")
            seen.add(record_id)
            counts = Counter(token for token in row["tokens"] if token in vocabulary)
            length = sum(counts.values())
            if length != n_tokens_by_id[record_id]:
                raise ValueError(f"评论 {record_id} 的入表词元量与全量输出不符。")
            if length >= MIN_TOKENS:
                distinct_share = len(counts) / length
                max_share = max(counts.values()) / length
                if distinct_share >= MIN_DISTINCT_SHARE and max_share <= MAX_TOKEN_SHARE:
                    profiles[record_id] = (distinct_share, max_share)
    if len(seen) != len(n_tokens_by_id):
        raise ValueError("分词序列遗漏固定数据中的评论编号。")
    return profiles


def representative_reviews(documents, profiles):
    """从高主题概率的主导评论中挑选不同正文，只保留脱敏原文摘录。"""
    eligible = documents.loc[documents["record_id"].isin(profiles)].copy()
    eligible["clean_text"] = eligible["review"].map(lambda value: " ".join(value.split()))
    eligible = eligible.loc[eligible["clean_text"].str.len().ge(MIN_CHARACTERS)]
    rows = []
    for topic in TOPICS:
        candidates = eligible.loc[eligible["dominant_topic"].eq(topic)].sort_values(
            [PROBABILITY_COLUMNS[topic], "n_tokens", "record_id"], ascending=[False, False, True],
        )
        seen = set()
        for _, candidate in candidates.iterrows():
            value = candidate["clean_text"]
            key = "".join(value.casefold().split())
            if key in seen:
                continue
            seen.add(key)
            redacted = CONTACT_PATTERN.sub("[联系方式已隐去]", value)
            excerpt = redacted[:MAX_EXCERPT_CHARACTERS]
            if len(redacted) > MAX_EXCERPT_CHARACTERS:
                excerpt += "…"
            record_id = int(candidate["record_id"])
            distinct_share, max_share = profiles[record_id]
            rows.append({
                "topic": topic, "rank": len(seen), "record_id": record_id, "category": candidate["cat"],
                "label": int(candidate["label"]), "topic_probability": candidate[PROBABILITY_COLUMNS[topic]],
                "n_tokens": int(candidate["n_tokens"]), "distinct_token_share": distinct_share,
                "max_token_share": max_share, "review_excerpt": excerpt,
            })
            if len(seen) == REPRESENTATIVES_PER_TOPIC:
                break
        if not seen:
            raise ValueError(f"Topic {topic} 没有满足已记录规则的代表性评论。")
    return pd.DataFrame(rows)


def summarize(model_dir, prepared_dir, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"请使用新的分析目录 {output_dir}。")
    documents, vocabulary, model, sequence = read_inputs(model_dir, prepared_dir)
    usable = inferred_documents(documents)
    keywords = topic_keywords(model, vocabulary)
    summary = describe_group(documents)
    categories = group_topics(documents, "cat", "category")
    sentiments = group_topics(documents, "label", "label")
    profiles = lexical_profiles(sequence, documents.set_index("record_id")["n_tokens"].to_dict(), set(vocabulary["token"]))
    examples = representative_reviews(documents, profiles)
    summary["n_representatives"] = summary["topic"].map(examples.groupby("topic").size())

    tables = {
        "topic_keywords.csv": keywords, "topic_summary.csv": summary,
        "representative_reviews.csv": examples, "category_topics.csv": categories,
        "sentiment_topics.csv": sentiments, "sentiment_differences.csv": sentiment_differences(sentiments),
        "category_js_distances.csv": category_distances(categories).reset_index(),
    }
    images = render_final_figures(keywords, summary, categories, sentiments)
    output_dir.mkdir(parents=True, exist_ok=False)
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False, encoding="utf-8-sig", mode="x")
    figures = output_dir / "figures"
    figures.mkdir()
    for filename, image in images.items():
        with (figures / filename).open("xb") as file:
            file.write(image)

    write_json(output_dir / "analysis_manifest.json", {
        "dataset_sha256": SPLIT_SHA256, "final_model_manifest_sha256": file_sha256(model_dir / "manifest.json"),
        "topic_ids": list(TOPICS), "n_documents": len(documents), "n_inferred": int(usable.sum()),
        "n_zero_words": int((~usable).sum()), "zero_document_ids": documents.loc[~usable, "record_id"].tolist(),
        "topic_weight": "主题词模型权重逐主题归一化后的概率",
        "share_denominator": "可推断主题的评论数，未推断记录保留编号",
        "sentiment_labels": LABEL_NAMES, "dataset_labels_usage": "仅拟合后的描述性统计",
        "category_js_distance_log_base": 2,
        "representative_selection": {
            "max_per_topic": REPRESENTATIVES_PER_TOPIC, "min_tokens_in_vocabulary": MIN_TOKENS,
            "min_characters": MIN_CHARACTERS, "min_distinct_token_share": MIN_DISTINCT_SHARE,
            "max_single_token_share": MAX_TOKEN_SHARE, "max_excerpt_characters": MAX_EXCERPT_CHARACTERS,
            "ranking": "主导主题内按概率降序，词元数降序，评论编号升序；按正文去重",
        },
        "artifact_sha256": {
            **{name: file_sha256(output_dir / name) for name in tables},
            **{f"figures/{name}": file_sha256(figures / name) for name in images},
        },
    })
    print(f"全量主题统计已保存至 {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=LDA_ROOT / "final_model")
    parser.add_argument("--prepared-dir", type=Path, default=LDA_ROOT / "prepared")
    parser.add_argument("--output-dir", type=Path, default=LDA_ROOT / "final_analysis")
    args = parser.parse_args()
    summarize(args.model_dir.resolve(), args.prepared_dir.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
