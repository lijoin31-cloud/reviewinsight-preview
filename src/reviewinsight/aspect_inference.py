"""用第二阶段的本地检查点给原评论或证据片段打分。"""

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .roberta import EVAL_BATCH_SIZE, LABELS, MAX_LENGTH


@dataclass(frozen=True)
class SentimentScores:
    """标签和未经校准的两类 softmax 分数。"""

    label: int
    negative_score: float
    positive_score: float

    @property
    def confidence(self) -> float:
        """所选标签的原始模型分数。"""
        return self.positive_score if self.label == 1 else self.negative_score


class RobertaAspectPredictor:
    """保持第二阶段推理的分词长度、批大小和 CUDA 精度。"""

    def __init__(self, model_dir: str | Path) -> None:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("当前推理设置需要支持原生 BF16 的 CUDA GPU。")

        artifact = Path(model_dir).resolve()
        if not (artifact / "model.safetensors").is_file():
            raise FileNotFoundError(f"未找到本地微调权重 {artifact / 'model.safetensors'}")

        self.device = torch.device("cuda", torch.cuda.current_device())
        self.tokenizer = AutoTokenizer.from_pretrained(
            artifact, use_fast=True, local_files_only=True, trust_remote_code=False,
        )
        model, loading_info = AutoModelForSequenceClassification.from_pretrained(
            artifact, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True,
        )
        if any(loading_info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise RuntimeError(f"微调权重加载与预期不一致 {loading_info}")
        if model.config.id2label != LABELS:
            raise ValueError(f"微调模型的标签映射与第二阶段不一致 {model.config.id2label}")
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> list[SentimentScores]:
        """按输入顺序返回分数，完全相同的正文在同一调用内只推理一次。"""
        unique_texts = list(dict.fromkeys(texts))
        by_text = {}
        for start in range(0, len(unique_texts), EVAL_BATCH_SIZE):
            batch = unique_texts[start : start + EVAL_BATCH_SIZE]
            inputs = self.tokenizer(
                batch, padding=True, truncation=True, max_length=MAX_LENGTH,
                pad_to_multiple_of=8, return_tensors="pt",
            ).to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(**inputs).logits

            # 在 FP32 下计算 softmax，标签顺序固定为负面、正面。
            logits = logits.float().cpu()
            if not torch.isfinite(logits).all():
                raise RuntimeError("RoBERTa 推理产生了非有限数值。")
            labels = logits.argmax(dim=1).tolist()
            scores = logits.softmax(dim=1).tolist()
            by_text.update({
                review: SentimentScores(label, negative, positive)
                for review, label, (negative, positive) in zip(batch, labels, scores, strict=True)
            })
        return [by_text[review] for review in texts]
