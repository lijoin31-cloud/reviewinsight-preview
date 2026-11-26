"""研究一：商品类别、整评情感与跨类别重复正文的敏感性分析。"""

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportion_confint

from category_plots import save_category_figures
from stat_models import fit_logit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reviewinsight.experiment import SPLIT_SHA256, load_splits, write_json


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_shopping_10_cats_splits.csv"
REFERENCE = "手机"
ALPHA = 0.05


def exclude_cross_category_texts(data):
    """仅在敏感性分析中排除完整重复组，保留原始固定数据。"""
    duplicates = data.loc[data.duplicated("review", keep=False)]
    groups = duplicates.groupby("review", sort=False)
    cross_category = groups["cat"].nunique().gt(1)
    same_label = groups["label"].nunique().eq(1)
    if not (
        len(groups) == 27 and len(duplicates) == 58
        and cross_category.all() and same_label.all()
    ):
        raise ValueError("同文组数量、标签或跨类别范围与确认的敏感性分析口径不一致。")
    sensitivity = data.loc[~data["record_id"].isin(duplicates["record_id"])].copy()
    excluded = duplicates[["record_id", "cat", "label"]].sort_values("record_id")
    if len(sensitivity) != 62_679:
        raise ValueError("敏感性分析应使用 62,679 条记录。")
    return sensitivity, excluded


def analyze_categories(data):
    """计算描述性结果、Pearson 检验和相对手机的 Logistic 回归。"""
    observed = pd.crosstab(data["cat"], data["label"]).rename_axis(index="category", columns=None)
    if list(observed.columns) != [0, 1] or len(observed) != 10 or REFERENCE not in observed.index:
        raise ValueError("列联表需包含十个商品类别、手机参考组和正负两个标签。")
    if observed.eq(0).any().any():
        raise ValueError("有类别缺少一种情感标签，需先核查回归分离风险。")
    observed = observed.rename(columns={0: "negative", 1: "positive"})
    summary = observed.reset_index()
    summary["total"] = summary["negative"] + summary["positive"]
    summary["positive_rate"] = summary["positive"] / summary["total"]
    summary["negative_rate"] = summary["negative"] / summary["total"]
    summary["positive_ci_lower"], summary["positive_ci_upper"] = proportion_confint(
        summary["positive"], summary["total"], alpha=ALPHA, method="wilson",
    )

    chi = chi2_contingency(observed, correction=False)
    expected = pd.DataFrame(chi.expected_freq, index=observed.index, columns=observed.columns)
    n_below_five = int(np.count_nonzero(chi.expected_freq < 5))
    if n_below_five:
        raise ValueError("列联表出现期望频数小于 5 的单元格，请先核查 Pearson 近似条件。")
    cramers_v = np.sqrt(chi.statistic / (len(data) * min(observed.shape[0] - 1, observed.shape[1] - 1)))
    test = {
        "test": "Pearson 卡方独立性检验（无连续性校正）",
        "null_hypothesis": "商品类别与整评情感标签独立",
        "alternative_hypothesis": "商品类别与整评情感标签有关联",
        "n_obs": len(data), "statistic": float(chi.statistic), "df": int(chi.dof),
        "p_value": float(chi.pvalue), "cramers_v": float(cramers_v),
        "expected_min": float(chi.expected_freq.min()), "expected_cells_lt_5": n_below_five,
        "expected_cell_count": observed.size, "alpha": ALPHA,
    }

    design = pd.get_dummies(data["cat"], dtype=float).drop(columns=REFERENCE)
    design.insert(0, "截距", 1.0)
    coefficients, model = fit_logit(design, data["label"], alpha=ALPHA)
    model.update({
        "reference_category": REFERENCE,
        "outcome": {0: "负面", 1: "正面"},
        "overall_null": "所有九个类别的对比系数均为零",
        "overall_alternative": "至少一个类别的对比系数不为零",
    })
    return summary, observed, expected, test, coefficients, model


def _save_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", mode="x", lineterminator="\r\n")


def _save_analysis(result, directory):
    summary, observed, expected, test, coefficients, model = result
    directory.mkdir(exist_ok=False)
    _save_csv(summary, directory / "category_summary.csv")
    _save_csv(observed.reset_index(), directory / "observed_counts.csv")
    _save_csv(expected.reset_index(), directory / "expected_counts.csv")
    _save_csv(coefficients, directory / "logit_coefficients.csv")
    write_json(directory / "chi_square.json", test)
    write_json(directory / "logit_model.json", model)


def compare_samples(main, sensitivity):
    fields = ["category", "total", "positive_rate"]
    paired = main[0][fields].merge(sensitivity[0][fields], on="category", suffixes=("_main", "_sensitivity"))
    paired["positive_rate_delta"] = paired["positive_rate_sensitivity"] - paired["positive_rate_main"]
    columns = ["term", "p_value", "odds_ratio", "or_ci_lower", "or_ci_upper"]
    a, b = (item[4].loc[item[4]["term"].ne("截距"), columns] for item in (main, sensitivity))
    contrasts = a.merge(b, on="term", suffixes=("_main", "_sensitivity"), validate="one_to_one")
    contrasts["odds_ratio_delta"] = contrasts["odds_ratio_sensitivity"] - contrasts["odds_ratio_main"]
    paired = paired.merge(contrasts, left_on="category", right_on="term", how="left", validate="one_to_one")
    changed = contrasts["p_value_main"].lt(ALPHA).ne(contrasts["p_value_sensitivity"].lt(ALPHA))
    summary = {
        "chi_square_change": sensitivity[3]["statistic"] - main[3]["statistic"],
        "cramers_v_change": sensitivity[3]["cramers_v"] - main[3]["cramers_v"],
        "significant_contrasts_main": a.loc[a["p_value"].lt(ALPHA), "term"].tolist(),
        "significant_contrasts_sensitivity": b.loc[b["p_value"].lt(ALPHA), "term"].tolist(),
        "contrasts_with_changed_significance": contrasts.loc[changed, "term"].tolist(),
    }
    return paired.drop(columns="term"), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    destination = parser.parse_args().output_dir.resolve()
    if destination.exists():
        parser.error(f"请使用新的输出目录，已存在 {destination}")

    data = pd.concat(load_splits(DATA_PATH).values(), ignore_index=True).sort_values("record_id")
    sensitivity_data, excluded = exclude_cross_category_texts(data)
    main_result = analyze_categories(data)
    sensitivity_result = analyze_categories(sensitivity_data)
    comparison, comparison_summary = compare_samples(main_result, sensitivity_result)

    destination.mkdir(parents=True, exist_ok=False)
    _save_analysis(main_result, destination / "main")
    _save_analysis(sensitivity_result, destination / "sensitivity")
    _save_csv(excluded, destination / "sensitivity" / "excluded_records.csv")
    _save_csv(comparison, destination / "sensitivity_comparison.csv")
    write_json(destination / "sensitivity_comparison.json", comparison_summary)
    save_category_figures(main_result[0], main_result[4], destination / "figures")
    write_json(destination / "run.json", {
        "dataset": DATA_PATH.relative_to(PROJECT_ROOT).as_posix(), "dataset_sha256": SPLIT_SHA256,
        "reference_category": REFERENCE, "alpha": ALPHA,
        "main_rows": len(data), "sensitivity_rows": len(sensitivity_data), "excluded_rows": len(excluded),
        "sensitivity_definition": "排除全部 27 组跨类别重复正文涉及的 58 条记录",
        "package_versions": {name: version(name) for name in (
            "pandas", "numpy", "scipy", "statsmodels", "patsy", "matplotlib",
        )},
    })
    print(f"研究一主分析和敏感性分析已保存至 {destination}")


if __name__ == "__main__":
    main()
