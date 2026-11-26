"""研究二：手机评论的属性命中、局部情感与整评标签。"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from phone_plots import save_phone_figures
from stat_models import fit_logit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reviewinsight.aspect_rules import ASPECTS
from reviewinsight.experiment import SPLIT_SHA256, file_sha256, load_splits, write_json


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_shopping_10_cats_splits.csv"
ABSA_PATH = PROJECT_ROOT / "experiments" / "absa" / "predictions"
EVALUATION_PATH = PROJECT_ROOT / "experiments" / "absa" / "evaluation" / "absa_metrics.json"
ALPHA = 0.05


def read_attribute_hits(path, phone):
    """逐条核对冻结预测的手机原文和划分，只把命中记录送入回归设计。"""
    predictions = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    if (
        set(predictions["review_id"]) != set(phone.index)
        or predictions.duplicated(["review_id", "aspect"]).any()
        or not predictions["review_id"].map(phone["review"]).eq(predictions["review"]).all()
        or not predictions["review_id"].map(phone["split"]).eq(predictions["split"]).all()
    ):
        raise ValueError(f"属性预测无法与固定手机数据逐条对齐：{path}")
    missed = predictions["aspect_status"].eq("未命中")
    hits = predictions.loc[predictions["aspect_status"].eq("已命中")].copy()
    if not (
        len(hits) + int(missed.sum()) == len(predictions)
        and predictions.loc[missed, "aspect"].eq("").all()
        and predictions.loc[missed, "status"].eq("未命中").all()
        and not set(hits["review_id"]) & set(predictions.loc[missed, "review_id"])
        and set(hits["aspect"]) == set(ASPECTS)
        and hits["status"].isin(["正常识别", "不确定", "混合"]).all()
        and hits.loc[hits["status"].eq("正常识别"), "sentiment"].isin(["正面", "负面"]).all()
        and hits.loc[hits["status"].ne("正常识别"), "sentiment"].eq("").all()
    ):
        raise ValueError(f"出现不一致的属性命中或情感状态：{path}")
    return hits


def summarize_attributes(hits, n_phone):
    """保留未命中与未明确极性，分别使用对应比例分母。"""
    results = []
    for aspect in ASPECTS:
        rows = hits.loc[hits["aspect"].eq(aspect)]
        mentions = len(rows)
        positive = int(rows["sentiment"].eq("正面").sum())
        negative = int(rows["sentiment"].eq("负面").sum())
        mixed = int(rows["status"].eq("混合").sum())
        uncertain = int(rows["status"].eq("不确定").sum())
        clear = positive + negative
        if clear:
            lower, upper = proportion_confint(positive, clear, alpha=ALPHA, method="wilson")
        else:
            lower = upper = None
        results.append({
            "aspect": aspect, "total": n_phone, "mentions": mentions,
            "mention_rate": mentions / n_phone, "positive": positive, "negative": negative,
            "mixed": mixed, "uncertain": uncertain, "unresolved": mixed + uncertain,
            "not_detected": n_phone - mentions, "n_clear": clear,
            "coverage": clear / mentions if mentions else None,
            "positive_rate": positive / clear if clear else None,
            "negative_rate": negative / clear if clear else None,
            "positive_ci_lower": lower, "positive_ci_upper": upper,
        })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    destination = parser.parse_args().output_dir.resolve()
    if destination.exists():
        parser.error(f"请使用新的输出目录，已存在 {destination}")

    data = pd.concat(load_splits(DATA_PATH).values(), ignore_index=True)
    phone = data.loc[data["cat"].eq("手机")].set_index("record_id").sort_index()
    if len(phone) != 2_323 or not phone.index.is_unique or phone["review"].duplicated().any():
        raise ValueError("手机样本量、编号或正文重复情况与已确认口径不符。")
    with (ABSA_PATH / "run.json").open(encoding="utf-8") as file:
        if json.load(file)["dataset_sha256"] != SPLIT_SHA256:
            raise ValueError("属性预测的固定数据版本与研究二不一致。")
    path_a, path_b = ABSA_PATH / "scheme_a.csv", ABSA_PATH / "scheme_b.csv"
    hits_a, hits_b = (read_attribute_hits(path, phone) for path in (path_a, path_b))
    keys = ["review_id", "aspect"]
    if set(hits_a[keys].itertuples(index=False, name=None)) != set(hits_b[keys].itertuples(index=False, name=None)):
        raise ValueError("两个方案的属性命中集合不一致。")

    summary = summarize_attributes(hits_b, len(phone))
    design = pd.crosstab(hits_b["review_id"], hits_b["aspect"]).reindex(
        index=phone.index, columns=ASPECTS, fill_value=0,
    ).astype(int)
    if not design.isin([0, 1]).all().all() or len(hits_b) != design.to_numpy().sum():
        raise ValueError("发现重复命中，六个自变量应是评论层面的二元指示。")
    predictor_data = design.copy()
    predictor_data.insert(0, "截距", 1.0)
    coefficients, model = fit_logit(predictor_data, phone["label"], alpha=ALPHA)
    model.update({
        "outcome": "固定数据的原始整条评论标签，0 负面、1 正面",
        "predictors": list(ASPECTS),
        "predictor_coding": "1 词典识别到该属性，0 词典未识别到该属性",
        "overall_null": "六个属性命中系数均为零",
        "overall_alternative": "至少一个属性命中系数不为零",
    })

    audit = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    if audit["dataset_sha256"] != SPLIT_SHA256 or audit["prediction_sha256"] != {
        "A": file_sha256(path_a), "B": file_sha256(path_b),
    }:
        raise ValueError("人工盲标验证与本次使用的属性预测版本不一致。")
    design.insert(0, "label", phone["label"])
    destination.mkdir(parents=True, exist_ok=False)
    for name, frame in {
        "attribute_summary.csv": summary,
        "phone_model_data.csv": design.reset_index(),
        "logit_coefficients.csv": coefficients,
    }.items():
        frame.to_csv(destination / name, index=False, encoding="utf-8-sig", mode="x", lineterminator="\r\n")
    write_json(destination / "logit_model.json", model)
    n_phone_with_hit = int(hits_b["review_id"].nunique())
    write_json(destination / "coverage.json", {
        "phone_reviews": len(phone), "reviews_with_hit": n_phone_with_hit,
        "review_hit_rate": n_phone_with_hit / len(phone), "reviews_with_no_hit": len(phone) - n_phone_with_hit,
        "matched_aspect_pairs": len(hits_b), "clear_pairs": int(summary["n_clear"].sum()),
        "mixed_pairs": int(summary["mixed"].sum()), "uncertain_pairs": int(summary["uncertain"].sum()),
        "annotation_reviews": audit["sample_reviews"],
        "annotation_aspect_detection_f1": audit["schemes"]["B"]["aspect_detection"]["f1"],
    })
    save_phone_figures(summary, coefficients, destination / "figures")
    write_json(destination / "run.json", {
        "dataset": DATA_PATH.relative_to(PROJECT_ROOT).as_posix(), "dataset_sha256": SPLIT_SHA256,
        "descriptive_sentiment_scheme": "B",
        "attribute_prediction_sha256": audit["prediction_sha256"],
        "human_evaluation_sha256": file_sha256(EVALUATION_PATH),
        "rows": len(phone), "alpha": ALPHA,
        "package_versions": {name: version(name) for name in (
            "pandas", "numpy", "scipy", "statsmodels", "patsy", "matplotlib",
        )},
    })
    print(f"研究二的属性统计与 Logistic 回归已保存至 {destination}")


if __name__ == "__main__":
    main()
