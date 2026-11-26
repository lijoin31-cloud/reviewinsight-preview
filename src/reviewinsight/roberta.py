"""在固定数据划分上微调 HFL 中文 RoBERTa Base。"""

import csv
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .experiment import SEED, evaluate_predictions, write_json


MODEL_ID = "hfl/chinese-roberta-wwm-ext"
EPOCHS = 3
MAX_LENGTH = 192
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
ACCUMULATION_STEPS = 2
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
CLIP_NORM = 1.0
LOG_INTERVAL = 100
LABELS = {0: "negative", 1: "positive"}


def _make_loader(frame, tokenizer, batch_size, shuffle=False):
    def collate(batch):
        texts, labels = zip(*batch)
        # 仅补齐到当前批次需要的长度，张量形状是（批大小，序列长度）。
        inputs = tokenizer(
            list(texts), padding=True, truncation=True, max_length=MAX_LENGTH,
            pad_to_multiple_of=8, return_tensors="pt",
        )
        inputs["labels"] = torch.tensor(labels, dtype=torch.long)
        return dict(inputs)

    records = list(zip(frame["review"], frame["label"]))
    generator = torch.Generator().manual_seed(SEED) if shuffle else None
    return DataLoader(
        records, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
        generator=generator, pin_memory=True,
    )


def _cuda_peaks(device):
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2),
    }


def _train_epoch(model, loader, optimizer, scheduler, device, epoch, progress, stream):
    model.train()
    num_rows = len(loader.dataset)
    loss_sum = torch.zeros((), device=device)
    processed = 0
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    for batch_number, batch in enumerate(loader):
        batch = {key: item.to(device, non_blocking=True) for key, item in batch.items()}
        batch_size = len(batch["labels"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss

        # 按样本数还原每个梯度累积窗口的平均损失，最后一个窗口可能不足 32 条。
        first_batch = batch_number - batch_number % ACCUMULATION_STEPS
        rows_in_update = min(
            TRAIN_BATCH_SIZE * ACCUMULATION_STEPS, num_rows - first_batch * TRAIN_BATCH_SIZE,
        )
        (loss * (batch_size / rows_in_update)).backward()
        loss_sum.add_(loss.detach() * batch_size)
        processed += batch_size

        end_of_update = (batch_number + 1) % ACCUMULATION_STEPS == 0
        if not end_of_update and batch_number + 1 < len(loader):
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        update_number = batch_number // ACCUMULATION_STEPS + 1
        if update_number == 1 or update_number % LOG_INTERVAL == 0 or processed == num_rows:
            mean_loss = loss_sum.item() / processed
            elapsed = perf_counter() - started
            peaks = _cuda_peaks(device)
            progress.writerow([
                epoch, update_number, processed, mean_loss, scheduler.get_last_lr()[0], elapsed,
                peaks["peak_allocated_mib"], peaks["peak_reserved_mib"],
            ])
            stream.flush()
            print(
                f"RoBERTa 第 {epoch}/{EPOCHS} 轮，已训练 {processed:,}/{num_rows:,} 条，"
                f"平均损失 {mean_loss:.4f}，已用 {elapsed:.1f} 秒，"
                f"显存分配峰值 {peaks['peak_allocated_mib']:.0f} MiB",
                flush=True,
            )

    torch.cuda.synchronize(device)
    return {"loss": loss_sum.item() / num_rows, "seconds": perf_counter() - started, **_cuda_peaks(device)}


@torch.inference_mode()
def _predict(model, loader, device):
    model.eval()
    scores = []
    loss_sum = torch.zeros((), device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    for batch in loader:
        batch = {key: item.to(device, non_blocking=True) for key, item in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(**batch)
        loss_sum.add_(output.loss * len(batch["labels"]))
        scores.append(output.logits.float().cpu())

    logits = torch.cat(scores)
    positive_probabilities = logits.softmax(dim=1)[:, 1].numpy()
    if not np.isfinite(positive_probabilities).all():
        raise RuntimeError("RoBERTa 评价产生非有限概率，已停止。")
    predicted = logits.argmax(dim=1).numpy()
    runtime = {
        "loss": loss_sum.item() / len(loader.dataset),
        "seconds": perf_counter() - started,
        **_cuda_peaks(device),
    }
    return predicted, positive_probabilities, runtime


def train_roberta(splits, run_dir, checkpoint_dir, revision):
    """选择验证集 F1 最高的权重，再在固定测试集上评价一次。"""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("RoBERTa 配置需要支持原生 BF16 的 CUDA GPU。")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(SEED)
    run_dir = Path(run_dir)
    checkpoint_dir = Path(checkpoint_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_dir, local_files_only=True, trust_remote_code=False, use_fast=True,
    )
    model, loading_info = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=False,
        weights_only=True,
        output_loading_info=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
        num_labels=2,
        id2label=LABELS,
        label2id={name: label for label, name in LABELS.items()},
    )
    missing = set(loading_info["missing_keys"])
    classifier = {"classifier.weight", "classifier.bias"}
    allowed_missing = classifier | {"bert.pooler.dense.weight", "bert.pooler.dense.bias"}
    if not classifier.issubset(missing) or missing - allowed_missing or loading_info["mismatched_keys"]:
        raise RuntimeError(f"通用预训练权重的加载结果超出预期：{loading_info}")
    print(f"RoBERTa 实际新初始化参数：{', '.join(sorted(missing))}", flush=True)
    model.to(device)

    train_loader = _make_loader(splits["train"], tokenizer, TRAIN_BATCH_SIZE, shuffle=True)
    validation_loader = _make_loader(splits["validation"], tokenizer, EVAL_BATCH_SIZE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, fused=True,
    )
    total_updates = EPOCHS * ceil(len(train_loader) / ACCUMULATION_STEPS)
    warmup_updates = ceil(WARMUP_RATIO * total_updates)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_updates, total_updates)

    write_json(run_dir / "config.json", {
        "model_id": MODEL_ID,
        "model_revision": revision,
        "seed": SEED,
        "labels": LABELS,
        "split_sizes": {name: len(frame) for name, frame in splits.items()},
        "epochs": EPOCHS,
        "max_length_including_special_tokens": MAX_LENGTH,
        "train_micro_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_accumulation_steps": ACCUMULATION_STEPS,
        "effective_train_batch_size": TRAIN_BATCH_SIZE * ACCUMULATION_STEPS,
        "precision": "BF16 CUDA autocast with FP32 parameters",
        "attention_implementation": "sdpa",
        "optimizer": "fused AdamW",
        "peak_learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "linear",
        "warmup_updates": warmup_updates,
        "total_updates": total_updates,
        "gradient_clip_norm": CLIP_NORM,
        "checkpoint_selection": "maximum positive-class validation F1; earliest epoch on ties",
        "newly_initialized_parameters": sorted(missing),
        "unused_checkpoint_parameters": sorted(loading_info["unexpected_keys"]),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "gpu": torch.cuda.get_device_name(device),
        "gpu_total_memory_mib": round(torch.cuda.get_device_properties(device).total_memory / 2**20, 2),
        "torch_version": str(torch.__version__),
        "cuda_runtime_version": torch.version.cuda,
    })

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    epochs = []
    training_started = perf_counter()
    with (run_dir / "train_progress.csv").open("x", encoding="utf-8", newline="") as stream:
        progress = csv.writer(stream)
        progress.writerow([
            "epoch", "optimizer_step_in_epoch", "samples_in_epoch", "running_train_loss",
            "learning_rate_for_next_step", "train_elapsed_seconds_in_epoch",
            "train_peak_allocated_mib", "train_peak_reserved_mib",
        ])
        for epoch in range(1, EPOCHS + 1):
            training = _train_epoch(model, train_loader, optimizer, scheduler, device, epoch, progress, stream)
            predicted, probabilities, validation = _predict(model, validation_loader, device)
            metrics, _ = evaluate_predictions(splits["validation"], predicted, probabilities)
            row = {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in training.items()},
                **{f"validation_{key}": value for key, value in validation.items()},
                **{f"validation_{key}": metrics[key] for key in ("accuracy", "precision", "recall", "f1")},
            }
            epochs.append(row)
            pd.DataFrame([row]).to_csv(run_dir / "validation_history.csv", mode="a", header=epoch == 1, index=False)
            print(f"RoBERTa 第 {epoch} 轮验证 F1 {metrics['f1']:.4f}", flush=True)
            if metrics["f1"] > best_f1:
                best_epoch = epoch
                best_f1 = metrics["f1"]
                # 在 CPU 保留最佳权重，避免为多个副本占用 GPU 显存。
                best_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    training_wall_seconds = perf_counter() - training_started

    model.load_state_dict(best_state)
    del best_state, scheduler, optimizer
    torch.cuda.empty_cache()
    model_dir = run_dir / "model"
    model_dir.mkdir(exist_ok=False)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    test_loader = _make_loader(splits["test"], tokenizer, EVAL_BATCH_SIZE)
    predicted, probabilities, testing = _predict(model, test_loader, device)
    metrics, predictions = evaluate_predictions(splits["test"], predicted, probabilities)
    write_json(run_dir / "test_metrics.json", metrics)
    predictions.to_csv(run_dir / "test_predictions.csv", index=False)
    write_json(run_dir / "training_summary.json", {
        "best_epoch": best_epoch,
        "best_validation_f1": best_f1,
        "training_wall_seconds_including_validation": training_wall_seconds,
        "train_epoch_seconds_total": sum(row["train_seconds"] for row in epochs),
        "validation_seconds_total": sum(row["validation_seconds"] for row in epochs),
        "train_peak_allocated_mib": max(row["train_peak_allocated_mib"] for row in epochs),
        "train_peak_reserved_mib": max(row["train_peak_reserved_mib"] for row in epochs),
        "test": testing,
    })
    return metrics
