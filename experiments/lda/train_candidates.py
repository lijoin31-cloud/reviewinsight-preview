"""拟合固定文本留出下的 LDA 候选模型，并保存留出集主题概率。"""

import argparse
import csv
from contextlib import nullcontext
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
from uuid import uuid4

import joblib
import numpy as np
import psutil
from scipy.sparse import load_npz
from sklearn.decomposition import LatentDirichletAllocation
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reviewinsight.experiment import file_sha256, write_json


TOPIC_COUNTS = (5, 8, 10, 12, 15)
SEEDS = (42, 43, 44)
ARTIFACT_NAMES = ("model.joblib", "holdout_topics.npy", "metrics.json")


def read_partition(prepared, partition):
    """核对矩阵行与编号文件及词频总数的一致性。"""
    matrix = load_npz(prepared / f"{partition}.npz").tocsr()
    with (prepared / f"{partition}_ids.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"record_id", "n_tokens"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{partition} 编号文件缺少 record_id 或 n_tokens。")
        rows = [(int(row["record_id"]), int(row["n_tokens"])) for row in reader]

    record_ids = np.array([row[0] for row in rows], dtype=np.int64)
    token_counts = np.array([row[1] for row in rows], dtype=np.int64)
    if len(record_ids) != matrix.shape[0] or len(np.unique(record_ids)) != len(record_ids):
        raise ValueError(f"{partition} 中的编号与矩阵行数不一致，或存在重复编号。")
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0) or np.any(matrix.data % 1):
        raise ValueError(f"{partition} 的输入应为非负的整数词频。")
    if not np.array_equal(token_counts, np.asarray(matrix.sum(axis=1)).ravel()):
        raise ValueError(f"{partition} 矩阵的逐行词元量与编号文件不一致。")
    nonzero = token_counts > 0
    if not nonzero.any():
        raise ValueError(f"{partition} 没有可用于 LDA 的词频行。")
    return matrix, record_ids, nonzero


def read_input_hashes(prepared):
    files = ["manifest.json", "development.npz", "development_ids.csv", "holdout.npz", "holdout_ids.csv"]
    return {filename: file_sha256(prepared / filename) for filename in files}


def reuse_candidate(directory, settings):
    """只复用设置和产物摘要都一致的完整结果。"""
    if not directory.exists():
        return None
    if any(not (directory / filename).is_file() for filename in ARTIFACT_NAMES):
        raise ValueError(f"已有候选目录缺少完整产物，请检查后再重试：{directory}")
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("settings") != settings:
        raise ValueError(f"已有候选的运行设置不同，请使用新的输出目录：{directory}")
    for filename in ("model.joblib", "holdout_topics.npy"):
        if metrics["artifact_sha256"].get(filename) != file_sha256(directory / filename):
            raise ValueError(f"已有候选的产物摘要不一致：{directory / filename}")
    return metrics


def save_candidate(directory, model, holdout_topics, metrics):
    """在同级暂存完整候选，再发布成独立目录。"""
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.parent / f".{directory.name}-{uuid4().hex}"
    staging.mkdir()
    try:
        joblib.dump(model, staging / "model.joblib", compress=3)
        np.save(staging / "holdout_topics.npy", holdout_topics, allow_pickle=False)
        metrics["artifact_sha256"] = {
            filename: file_sha256(staging / filename)
            for filename in ("model.joblib", "holdout_topics.npy")
        }
        write_json(staging / "metrics.json", metrics)
        staging.rename(directory)
    finally:
        if staging.is_dir():
            for filename in ARTIFACT_NAMES:
                (staging / filename).unlink(missing_ok=True)
            staging.rmdir()


def train_candidate(development, holdout, holdout_nonzero, settings, temp_folder):
    k = settings["k"]
    model = LatentDirichletAllocation(
        n_components=k,
        learning_method=settings["learning_method"],
        max_iter=settings["max_iter"],
        max_doc_update_iter=settings["max_doc_update_iter"],
        mean_change_tol=settings["mean_change_tol"],
        evaluate_every=-1,
        n_jobs=settings["jobs"],
        random_state=settings["seed"],
        verbose=1,
    )
    process = psutil.Process()
    rss_before = process.memory_info().rss
    workers = nullcontext()
    if settings["jobs"] > 1:
        workers = joblib.parallel_config(
            backend="loky", inner_max_num_threads=1, temp_folder=str(temp_folder), max_nbytes=None,
        )
    with threadpool_limits(limits=1), workers:
        wall_start, cpu_start = perf_counter(), process_time()
        model.fit(development)
        fit_seconds, fit_cpu_seconds = perf_counter() - wall_start, process_time() - cpu_start
        wall_start, cpu_start = perf_counter(), process_time()
        perplexity = float(model.perplexity(holdout))
        scores = model.transform(holdout)
        evaluation_seconds = perf_counter() - wall_start
        evaluation_cpu_seconds = process_time() - cpu_start

    if not np.isfinite(perplexity) or perplexity <= 0:
        raise ValueError("留出困惑度无效。")
    if not np.isfinite(model.components_).all() or (model.components_ <= 0).any():
        raise ValueError("模型输出无效的主题词权重。")
    if not np.isfinite(scores).all() or (scores < 0).any() or not np.allclose(scores.sum(axis=1), 1):
        raise ValueError("留出主题概率无效。")

    full_scores = np.full((len(holdout_nonzero), k), np.nan, dtype=np.float32)
    full_scores[holdout_nonzero] = scores
    memory = process.memory_info()
    metrics = {
        "k": k,
        "seed": settings["seed"],
        "perplexity": perplexity,
        "fit_seconds": fit_seconds,
        "fit_process_cpu_seconds": fit_cpu_seconds,
        "evaluation_seconds": evaluation_seconds,
        "evaluation_process_cpu_seconds": evaluation_cpu_seconds,
        "n_iter": int(model.n_iter_),
        "document_topic_prior": float(model.doc_topic_prior_),
        "topic_word_prior": float(model.topic_word_prior_),
        "development_nonzero_rows": int(development.shape[0]),
        "holdout_nonzero_rows": int(holdout.shape[0]),
        "holdout_rows": len(holdout_nonzero),
        "holdout_zero_rows": int((~holdout_nonzero).sum()),
        "holdout_tokens": int(holdout.sum()),
        "vocabulary_size": int(development.shape[1]),
        "logical_cpus": os.cpu_count(),
        "process_rss_before_mib": rss_before / 2**20,
        "process_rss_after_mib": memory.rss / 2**20,
        "process_peak_working_set_mib": getattr(memory, "peak_wset", memory.rss) / 2**20,
        "settings": settings,
    }
    return model, full_scores, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--k", action="append", type=int, choices=TOPIC_COUNTS, help="可重复，默认全部候选主题数")
    parser.add_argument("--seed", action="append", type=int, choices=SEEDS, help="可重复，默认全部固定种子")
    parser.add_argument("--jobs", type=int, default=1, help="每次拟合的内部作业数")
    parser.add_argument("--max-iter", type=int, default=10, help="每个候选的批量迭代次数")
    args = parser.parse_args()
    if args.jobs < 1 or args.max_iter < 1:
        parser.error("--jobs 与 --max-iter 必须为正整数")

    prepared = args.prepared_dir.resolve()
    output = args.output_dir.resolve()
    hashes = read_input_hashes(prepared)
    development, development_ids, development_nonzero = read_partition(prepared, "development")
    holdout, holdout_ids, holdout_nonzero = read_partition(prepared, "holdout")
    if development.shape[1] != holdout.shape[1] or np.intersect1d(development_ids, holdout_ids).size:
        raise ValueError("开发与留出矩阵必须同词表，记录编号不得重叠。")
    fit_development = development[development_nonzero]
    scored_holdout = holdout[holdout_nonzero]
    common_settings = {
        "input_sha256": hashes,
        "learning_method": "batch",
        "jobs": args.jobs,
        "max_iter": args.max_iter,
        "max_doc_update_iter": 100,
        "mean_change_tol": 0.001,
        "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")},
    }

    for k in dict.fromkeys(args.k or TOPIC_COUNTS):
        for seed in dict.fromkeys(args.seed or SEEDS):
            target = output / f"k_{k:02d}" / f"seed_{seed}"
            settings = {**common_settings, "k": k, "seed": seed}
            previous = reuse_candidate(target, settings)
            if previous is not None:
                print(f"K={k}，种子={seed} 复用已核对的结果，留出困惑度 {previous['perplexity']:.3f}。", flush=True)
                continue

            output.mkdir(parents=True, exist_ok=True)
            print(f"开始 K={k}，种子={seed}，开发非零行 {len(development_ids)} 条中的 {fit_development.shape[0]} 条。", flush=True)
            model, topics, metrics = train_candidate(fit_development, scored_holdout, holdout_nonzero, settings, output)
            metrics["development_rows"] = len(development_ids)
            metrics["development_zero_rows"] = int((~development_nonzero).sum())
            save_candidate(target, model, topics, metrics)
            print(f"完成 K={k}，种子={seed}，留出困惑度 {metrics['perplexity']:.3f}，拟合 {metrics['fit_seconds']:.1f} 秒。", flush=True)


if __name__ == "__main__":
    main()
