"""用六列人工盲标比较已保存的 A、B 两种方案。"""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reviewinsight.aspect_evaluation import sample_phone_test
from reviewinsight.aspect_rules import ASPECTS
from reviewinsight.aspect_validation import compare_common_clear, evaluate_phone_aspects
from reviewinsight.experiment import SEED, SPLIT_SHA256, file_sha256, load_splits, write_json


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_shopping_10_cats_splits.csv"
ABSA_PATH = PROJECT_ROOT / "experiments" / "absa"
REQUIRED_COLUMNS = ["review_id", "review", "aspect", "is_present", "evidence_text", "sentiment"]
LABEL_ALIASES = {"正向": "正面", "负向": "负面"}
SENTIMENT_LABELS = {"正面", "负面", "混合", "不确定"}


def to_legacy_annotations(annotations):
    """校验用户填写内容，在内存中适配已有评价接口。"""
    if annotations.columns.tolist() != REQUIRED_COLUMNS:
        raise ValueError(f"六列表的字段必须依次为 {', '.join(REQUIRED_COLUMNS)}。")
    presence = annotations["is_present"].str.strip()
    evidence = annotations["evidence_text"].str.strip()
    raw_sentiment = annotations["sentiment"].str.strip()
    sentiment = raw_sentiment.replace(LABEL_ALIASES)
    present = presence.eq("涉及")
    absent = presence.eq("未涉及")
    if not (present | absent).all():
        raise ValueError("每行的 is_present 应为「涉及」或「未涉及」，请检查留空或拼写。")
    if (absent & (evidence.ne("") | sentiment.ne(""))).any():
        raise ValueError("未涉及的属性应留空证据与情感。")
    if (present & (evidence.eq("") | ~sentiment.isin(SENTIMENT_LABELS))).any():
        raise ValueError("涉及的属性需要原文证据及有效的情感标签。")

    rows = annotations.loc[present, ["review_id", "review", "aspect"]].assign(
        evidence=evidence[present], sentiment=sentiment[present],
    )
    for row in rows.itertuples(index=False):
        pieces = [text.strip() for text in row.evidence.replace("|", "｜").split("｜") if text.strip()]
        if not pieces or any(piece not in row.review for piece in pieces):
            raise ValueError(f"评论 {row.review_id} 的「{row.aspect}」证据需取自原文。")
        if row.sentiment == "混合" and len(pieces) < 2:
            raise ValueError(f"评论 {row.review_id} 的「{row.aspect}」混合情感需要用「｜」连接两段证据。")

    legacy = annotations[["review_id", "review", "aspect"]].assign(
        manual_evidence_text=evidence, manual_sentiment=sentiment.mask(absent, "未提及"),
    )
    alias_counts = {label: int(raw_sentiment.eq(label).sum()) for label in LABEL_ALIASES}
    return legacy, alias_counts


def _write_tables(destination, results, matched):
    keys = ["review_id", "aspect"]
    compare = matched["A"].rename(columns={
        "predicted_present": "a_predicted_present", "predicted_sentiment": "a_predicted_sentiment",
    })
    compare = compare.merge(
        matched["B"][keys + ["predicted_present", "predicted_sentiment"]].rename(columns={
            "predicted_present": "b_predicted_present", "predicted_sentiment": "b_predicted_sentiment",
        }), on=keys, validate="one_to_one",
    )
    compare.to_csv(destination / "aligned_predictions.csv", encoding="utf-8-sig", index=False, mode="x")

    per_aspect = []
    for scheme, scored in results.items():
        for aspect, summary in scored["by_aspect"].items():
            detection = summary["aspect_detection"]
            polarity = summary["aspect_sentiment"]
            per_aspect.append({
                "scheme": scheme, "aspect": aspect,
                **{f"detection_{name}": value for name, value in detection.items()},
                **{f"sentiment_{name}": polarity[name] for name in (
                    "accuracy", "precision", "recall", "f1", "n_scored_pairs", "n_gold_clear_pairs",
                )},
            })
    pd.DataFrame(per_aspect).to_csv(destination / "per_aspect.csv", encoding="utf-8-sig", index=False, mode="x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, default=ABSA_PATH / "predictions")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error(f"结果目录已存在，请使用新路径 {destination}")

    annotations = pd.read_csv(args.annotations, encoding="utf-8-sig", keep_default_na=False)
    legacy, alias_counts = to_legacy_annotations(annotations)
    sample = sample_phone_test(load_splits(DATA_PATH)["test"], size=60, seed=SEED)
    with (args.predictions_dir / "run.json").open(encoding="utf-8") as file:
        if json.load(file)["dataset_sha256"] != SPLIT_SHA256:
            raise ValueError("预测结果使用的划分与本次评价不一致。")

    results, matched, prediction_hashes = {}, {}, {}
    for name in ("A", "B"):
        prediction_path = args.predictions_dir / f"scheme_{name.lower()}.csv"
        predictions = pd.read_csv(prediction_path, encoding="utf-8-sig", keep_default_na=False)
        results[name], matched[name] = evaluate_phone_aspects(legacy, predictions, sample, ASPECTS)
        prediction_hashes[name] = file_sha256(prediction_path)

    common = compare_common_clear(matched["A"], matched["B"])
    destination.mkdir(parents=True, exist_ok=False)
    _write_tables(destination, results, matched)
    write_json(destination / "absa_metrics.json", {
        "sample_reviews": len(sample), "sample_aspect_pairs": len(legacy), "sampling_seed": SEED,
        "annotation_file": str(args.annotations.resolve()), "annotation_sha256": file_sha256(args.annotations),
        "annotation_label_aliases": LABEL_ALIASES, "annotation_alias_counts": alias_counts,
        "dataset_sha256": SPLIT_SHA256, "prediction_sha256": prediction_hashes,
        "human_sentiment_counts": {str(label): int(count) for label, count in
                                     legacy["manual_sentiment"].value_counts().items()},
        "schemes": results, "common_clear_comparison": common,
    })
    print(f"完成两方案评价，输出为 {destination}")


if __name__ == "__main__":
    main()
