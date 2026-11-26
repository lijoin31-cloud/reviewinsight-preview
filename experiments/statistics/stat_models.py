"""固定设计矩阵上的二元 Logistic 极大似然拟合与诊断。"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import chi2
from statsmodels.discrete.discrete_model import Logit
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
    PerfectSeparationError,
    PerfectSeparationWarning,
)


def _validate_design(design, labels):
    if not isinstance(design, pd.DataFrame) or design.columns.has_duplicates:
        raise ValueError("设计矩阵须为列名唯一的 DataFrame。")
    if isinstance(labels, pd.Series) and not design.index.equals(labels.index):
        raise ValueError("设计矩阵和标签的索引不一致。")

    matrix = design.to_numpy(dtype=float)
    outcome = np.asarray(labels, dtype=float)
    if matrix.shape[1] < 2 or outcome.shape != (matrix.shape[0],):
        raise ValueError("设计矩阵应有截距和至少一个自变量，并与一维标签逐行对应。")
    if not np.isfinite(matrix).all() or set(np.unique(outcome)) != {0, 1}:
        raise ValueError("设计值须为有限数，情感标签应同时包含 0 和 1。")

    intercepts = np.flatnonzero((matrix == 1).all(axis=0))
    if len(intercepts) != 1:
        raise ValueError("设计矩阵需有且仅有一列全 1 的截距。")
    rank = np.linalg.matrix_rank(matrix)
    if rank != matrix.shape[1]:
        raise ValueError(f"Logistic 设计矩阵不满秩（秩 {rank}，参数数 {matrix.shape[1]}）。")
    return matrix, outcome, int(intercepts[0])


def _check_separation(matrix, outcome):
    # 相同的设计行若在两类均出现，任何分离方向在这一行上的内积须为 0。
    rows, inverse = np.unique(matrix, axis=0, return_inverse=True)
    positives = np.bincount(inverse, weights=outcome)
    negatives = np.bincount(inverse) - positives
    mixed = rows[(positives > 0) & (negatives > 0)]
    mixed_rank = int(np.linalg.matrix_rank(mixed)) if len(mixed) else 0
    if mixed_rank < matrix.shape[1]:
        signed = np.vstack((rows[positives > 0], -rows[negatives > 0]))
        # 任一可分方向都有非负间隔且至少一个正间隔，可缩放至间隔和至少为 1。
        feasibility = linprog(
            np.zeros(matrix.shape[1]),
            A_ub=np.vstack((-signed, -signed.sum(axis=0))),
            b_ub=np.append(np.zeros(len(signed)), -1),
            bounds=(None, None),
            method="highs",
        )
        if feasibility.success:
            raise ValueError("检测到完全或准完全分离，常规 Logistic 最大似然估计不适用。")
        if feasibility.status != 2:
            raise RuntimeError(f"无法核验 Logistic 分离条件：{feasibility.message}")
    return {
        "distinct_design_patterns": len(rows),
        "patterns_with_both_labels": len(mixed),
        "rank_of_patterns_with_both_labels": mixed_rank,
        "separation_detected": False,
    }


def _influence(matrix, outcome, probability, covariance):
    # Fisher 信息为 X'WX，杠杆值可以逐行求得，无需构建 n × n 矩阵。
    n_obs, n_parameters = matrix.shape
    weight = probability * (1 - probability)
    leverage = weight * np.einsum("ij,jk,ik->i", matrix, covariance, matrix)
    defined = (weight > 0) & (leverage < 1)
    standardized = (outcome[defined] - probability[defined]) / np.sqrt(weight[defined] * (1 - leverage[defined]))
    cook = standardized**2 * leverage[defined] / (n_parameters * (1 - leverage[defined]))
    leverage_threshold = 2 * n_parameters / n_obs
    cook_threshold = 4 / n_obs
    return {
        "max_leverage": float(leverage.max()),
        "leverage_heuristic_threshold": leverage_threshold,
        "n_above_leverage_threshold": int(np.count_nonzero(leverage > leverage_threshold)),
        "max_abs_standardized_pearson": float(np.abs(standardized).max()) if len(standardized) else None,
        "abs_standardized_pearson_heuristic_threshold": 3.0,
        "n_above_standardized_pearson_threshold": int(np.count_nonzero(np.abs(standardized) > 3)),
        "max_approximate_cooks_distance": float(cook.max()) if len(cook) else None,
        "cooks_heuristic_threshold": cook_threshold,
        "n_above_cooks_threshold": int(np.count_nonzero(cook > cook_threshold)),
        "n_undefined_influence": int(n_obs - np.count_nonzero(defined)),
    }


def fit_logit(design: pd.DataFrame, labels, alpha: float = 0.05) -> tuple[pd.DataFrame, dict]:
    """拟合未惩罚的 Logit，输出 Wald 区间与相对仅截距模型的 LR 检验。"""
    if not 0 < alpha < 1:
        raise ValueError("alpha 应在 0 与 1 之间。")
    matrix, outcome, intercept = _validate_design(design, labels)
    separation = _check_separation(matrix, outcome)
    model = Logit(outcome, matrix, check_rank=True)
    model.raise_on_perfect_prediction = True
    critical_warnings = (RuntimeWarning, ConvergenceWarning, HessianInversionWarning, PerfectSeparationWarning)
    try:
        with warnings.catch_warnings(record=True) as observed:
            for warning_type in critical_warnings:
                warnings.simplefilter("always", warning_type)
            result = model.fit(method="newton", maxiter=100, disp=False)
    except PerfectSeparationError as error:
        raise ValueError("Statsmodels 拟合检测到完全分离。") from error
    except np.linalg.LinAlgError as error:
        raise RuntimeError("Logistic 拟合无法求逆，请检查分离或信息矩阵。") from error
    messages = [str(item.message) for item in observed if issubclass(item.category, critical_warnings)]
    if messages or not result.mle_retvals.get("converged", False):
        raise RuntimeError("Logistic 拟合未通过数值检查：" + "；".join(messages or ["未收敛"]))

    coefficients = np.asarray(result.params)
    errors = np.asarray(result.bse)
    z_values = np.asarray(result.tvalues)
    p_values = np.asarray(result.pvalues)
    intervals = np.asarray(result.conf_int(alpha=alpha))
    covariance = np.asarray(result.cov_params())
    probability = np.asarray(result.predict())
    if not all(np.isfinite(values).all() for values in (
        coefficients, errors, z_values, p_values, intervals, covariance, probability,
    )) or (errors <= 0).any():
        raise RuntimeError("Logistic 拟合产生无效的标准误、预测值或置信区间。")
    with np.errstate(over="ignore", under="ignore"):
        odds_ratios = np.exp(coefficients)
        odds_intervals = np.exp(intervals)
    if not np.isfinite(odds_ratios).all() or not np.isfinite(odds_intervals).all() or (odds_intervals <= 0).any():
        raise RuntimeError("OR 或其置信区间超出可表示范围，请检查模型是否接近分离。")

    table = pd.DataFrame({
        "term": design.columns,
        "coefficient": coefficients,
        "std_error": errors,
        "z_statistic": z_values,
        "p_value": p_values,
        "odds_ratio": odds_ratios,
        "or_ci_lower": odds_intervals[:, 0],
        "or_ci_upper": odds_intervals[:, 1],
    })

    n_obs, n_parameters = matrix.shape
    positive = int(outcome.sum())
    positive_rate = positive / n_obs
    null_ll = float(positive * np.log(positive_rate) + (n_obs - positive) * np.log1p(-positive_rate))
    full_ll = float(result.llf)
    if not np.isfinite(full_ll) or full_ll < null_ll - 1e-7:
        raise RuntimeError("完整模型的对数似然无效或低于仅截距模型。")
    lr = max(0.0, 2 * (full_ll - null_ll))
    predictors = [position for position in range(n_parameters) if position != intercept]
    correlation = np.atleast_2d(np.corrcoef(matrix[:, predictors], rowvar=False))
    vif = np.diag(np.linalg.inv(correlation))
    summary = {
        "n_obs": n_obs,
        "n_parameters": n_parameters,
        "df_model": n_parameters - 1,
        "df_residual": n_obs - n_parameters,
        "log_likelihood": full_ll,
        "null_log_likelihood": null_ll,
        "lr_statistic": lr,
        "lr_df": n_parameters - 1,
        "lr_p_value": float(chi2.sf(lr, n_parameters - 1)),
        "mcfadden_r2": 1 - full_ll / null_ll,
        "converged": True,
        "confidence_level": 1 - alpha,
        "diagnostics": {
            "iterations": int(result.mle_retvals["iterations"]),
            "design_rank": n_parameters,
            "vif": {str(design.columns[position]): float(value) for position, value in zip(predictors, vif, strict=True)},
            "min_fitted_probability": float(probability.min()),
            "max_fitted_probability": float(probability.max()),
            **separation,
            **_influence(matrix, outcome, probability, covariance),
        },
    }
    return table, summary
