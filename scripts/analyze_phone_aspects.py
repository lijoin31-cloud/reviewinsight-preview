"""ReviewInsight 手机评论属性分析、盲标抽样和独立评分。"""

import argparse
import json
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reviewinsight.aspect_evaluation import (
    evaluate_absa, make_annotation_template, sample_phone_test, summarize_predictions,
)
from reviewinsight.aspect_rules import ASPECTS, load_aspect_dictionary
from reviewinsight.experiment import SEED, SPLIT_SHA256, file_sha256, load_splits, write_json


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_shopping_10_cats_splits.csv"
DICTIONARY_PATH = PROJECT_ROOT / "src" / "reviewinsight" / "phone_aspects.json"
RULES_PATH = DICTIONARY_PATH.with_name("aspect_rules.py")
STAGE2_RUN = PROJECT_ROOT / "experiments" / "sentiment" / "roberta_base"
MODEL_PATH = STAGE2_RUN / "model"
CACHED_TEST_PATH = STAGE2_RUN / "test_predictions.csv"
SAMPLE_SIZE = 60
SCHEME_FILES = {"A": "scheme_a.csv", "B": "scheme_b.csv"}


def _write_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", mode="x", lineterminator="\r\n")


def _get_sample(splits):
    return sample_phone_test(splits["test"], size=SAMPLE_SIZE, seed=SEED)


def _create_annotations(splits, destination):
    sample = _get_sample(splits)
    template = make_annotation_template(sample, ASPECTS)
    destination.mkdir(parents=True, exist_ok=False)
    _write_csv(template, destination / "annotation_template.csv")
    write_json(destination / "sample.json", {
        "dataset_sha256": SPLIT_SHA256,
        "sampling": "手机固定测试集内按整条评论正负标签等比例分层抽样",
        "seed": SEED,
        "reviews": len(sample),
        "rows": len(template),
        "original_label_counts": {str(label): int(count) for label, count in sample["label"].value_counts().items()},
    })


def _predict(splits, destination):
    from reviewinsight.absa import MIN_DIRECTIONAL_SCORE, analyze_phone_reviews, summarize_aspects
    from reviewinsight.aspect_inference import RobertaAspectPredictor
    from reviewinsight.roberta import EVAL_BATCH_SIZE, MAX_LENGTH, MODEL_ID

    started = perf_counter()
    dictionary = load_aspect_dictionary(DICTIONARY_PATH)
    phone = pd.concat(splits.values(), ignore_index=True).query("cat == '手机'")
    cached = pd.read_csv(CACHED_TEST_PATH, encoding="utf-8", keep_default_na=False)
    predictor = RobertaAspectPredictor(MODEL_PATH)
    a, b, evidence, whole, counts = analyze_phone_reviews(phone, dictionary, predictor, cached)
    schemes = {"A": a, "B": b}
    status = {name: summarize_predictions(frame, phone, ASPECTS) for name, frame in schemes.items()}
    per_aspect = pd.concat([
        summarize_aspects(frame).assign(scheme=name) for name, frame in schemes.items()
    ], ignore_index=True)

    # 展示案例取自非测试评论，以免人工标注接触到测试预测。
    examples = (
        b.loc[b["split"].ne("test") & b["status"].eq("正常识别")]
        .sort_values(["confidence", "review_id"], ascending=[False, True])
        .drop_duplicates(["aspect", "sentiment"])
        .sort_values(["aspect", "sentiment"])
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name, frame in schemes.items():
        _write_csv(frame, destination / SCHEME_FILES[name])
    _write_csv(evidence, destination / "scheme_b_evidence.csv")
    _write_csv(whole, destination / "scheme_a_review_scores.csv")
    _write_csv(per_aspect, destination / "aspect_summary.csv")
    _write_csv(examples, destination / "development_examples.csv")
    write_json(destination / "coverage_and_status.json", status)
    copyfile(DICTIONARY_PATH, destination / "dictionary.json")
    write_json(destination / "run.json", {
        "dataset_sha256": SPLIT_SHA256,
        "dictionary_sha256": file_sha256(DICTIONARY_PATH),
        "rules_sha256": file_sha256(RULES_PATH),
        "model_id": MODEL_ID,
        "model_dir": MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "model_weights_sha256": file_sha256(MODEL_PATH / "model.safetensors"),
        "stage2_test_predictions_sha256": file_sha256(CACHED_TEST_PATH),
        "minimum_directional_score": MIN_DIRECTIONAL_SCORE,
        "score_definition": "原始 softmax 分数；缓存测试预测的负面分数为 1 减去其正面分数",
        "aspect_counts_unit": "去重后的评论与属性组合",
        "positive_negative_share_denominator": "同属性下明确判为正面或负面的评论数",
        "max_tokens": MAX_LENGTH,
        "batch_size": EVAL_BATCH_SIZE,
        "device": str(predictor.device),
        "dtype": "CUDA BF16 autocast；FP32 softmax",
        "phone_reviews_by_split": {key: int(count) for key, count in phone["split"].value_counts().items()},
        "processed_counts": counts,
        "elapsed_seconds": perf_counter() - started,
    })


def _evaluate(splits, annotation_path, prediction_dir, destination):
    sample = _get_sample(splits)
    with (prediction_dir / "run.json").open(encoding="utf-8") as file:
        if json.load(file)["dataset_sha256"] != SPLIT_SHA256:
            raise ValueError("预测结果使用的数据划分与盲标样本不一致。")
    annotations = pd.read_csv(annotation_path, encoding="utf-8-sig", keep_default_na=False)
    metrics = {}
    for name, filename in SCHEME_FILES.items():
        predictions = pd.read_csv(prediction_dir / filename, encoding="utf-8-sig", keep_default_na=False)
        metrics[name] = evaluate_absa(annotations, predictions, sample, ASPECTS)
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "absa_metrics.json", {
        "sample_reviews": len(sample),
        "seed": SEED,
        "dataset_sha256": SPLIT_SHA256,
        "annotation_sha256": file_sha256(annotation_path),
        "schemes": metrics,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    annotation = commands.add_parser("annotation", help="生成独立盲标表")
    prediction = commands.add_parser("predict", help="对全部手机评论运行 A 与 B")
    evaluation = commands.add_parser("evaluate", help="用已完成的人工标注评价 A 与 B")
    for command in (annotation, prediction, evaluation):
        command.add_argument("--output-dir", type=Path, required=True)
    evaluation.add_argument("--annotations", type=Path, required=True)
    evaluation.add_argument("--predictions-dir", type=Path, required=True)
    args = parser.parse_args()

    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error(f"请使用新的输出目录，已存在 {destination}")
    splits = load_splits(DATA_PATH)
    if args.command == "annotation":
        _create_annotations(splits, destination)
    elif args.command == "predict":
        _predict(splits, destination)
    else:
        _evaluate(splits, args.annotations, args.predictions_dir, destination)
    print(f"完成，输出目录为 {destination}", flush=True)


if __name__ == "__main__":
    main()
