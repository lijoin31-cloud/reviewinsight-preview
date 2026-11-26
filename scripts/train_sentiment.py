"""顺序运行 ReviewInsight 的情感分类实验。"""

import argparse
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reviewinsight.experiment import SEED, SPLIT_COUNTS, SPLIT_SHA256, file_sha256, load_splits, write_json


SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "online_shopping_10_cats_splits.csv"
ROBERTA_REVISION = "5c58d0b8ec1d9014354d691c538661bf00bfdb44"
ROBERTA_WEIGHTS_SHA256 = "1ded5a5a1c7841dee6e47942f7b5bf2bcf6f73ff19197580f852f7f638f86b35"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["tfidf", "roberta"])
    parser.add_argument("--output-dir", type=Path, required=True, help="本次实验的新输出目录")
    parser.add_argument("--checkpoint-dir", type=Path, help="官方 RoBERTa 固定版本的本地文件目录")
    args = parser.parse_args()

    if args.model == "roberta":
        if args.checkpoint_dir is None:
            parser.error("运行 RoBERTa 时需要 --checkpoint-dir")
        weights = args.checkpoint_dir / "pytorch_model.bin"
        if not weights.is_file() or file_sha256(weights) != ROBERTA_WEIGHTS_SHA256:
            parser.error(f"本地权重与已核对的 HFL 发布版本不一致：{weights}")
        from reviewinsight.roberta import train_roberta
    else:
        from reviewinsight.tfidf import train_tfidf

    splits = load_splits(SPLIT_PATH)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    packages = ["numpy", "pandas", "scikit-learn"]
    packages += ["jieba", "joblib"] if args.model == "tfidf" else ["torch", "transformers"]
    write_json(output_dir / "run.json", {
        "model": args.model,
        "started_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "seed": SEED,
        "data": str(SPLIT_PATH.relative_to(PROJECT_ROOT)),
        "data_sha256": SPLIT_SHA256,
        "split_sizes": SPLIT_COUNTS,
        "class_labels": {0: "负向", 1: "正向"},
        "versions": {package: version(package) for package in packages},
        "python": sys.version.split()[0],
    })

    if args.model == "tfidf":
        metrics = train_tfidf(splits, output_dir)
    else:
        metrics = train_roberta(splits, output_dir, args.checkpoint_dir.resolve(), ROBERTA_REVISION)
    print(f"实验产物：{output_dir}", flush=True)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
