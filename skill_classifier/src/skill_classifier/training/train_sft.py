"""LoRA 监督微调。

用法（在 skill_classifier 目录下）：
    PYTHONPATH=src python -m skill_classifier.training.train_sft \
        --config configs/sft_qwen3_0.6b.yaml

依赖：torch / transformers / datasets / peft / trl / accelerate / pyyaml。
"""

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from ..prompts import SYSTEM_PROMPT
from .metrics import TrainingMetricsCallback


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _to_conversational(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["completion"]},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _prepare(dataset: Dataset) -> Dataset:
    return dataset.map(
        _to_conversational,
        remove_columns=dataset.column_names,
        desc="转换为 chat 格式",
    )


def build_lora_config(config: dict[str, Any]) -> LoraConfig:
    lora = config["lora"]
    return LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora["target_modules"]),
    )


def train(
    config: dict[str, Any],
    *,
    train_file: str | None = None,
    eval_file: str | None = None,
    max_steps: int = -1,
    output_dir: str | None = None,
) -> None:
    train_path = train_file or config["train_file"]
    eval_path = eval_file or config.get("eval_file")
    run_output_dir = output_dir or config["output_dir"]

    train_dataset = _prepare(load_dataset("json", data_files=train_path, split="train"))
    eval_dataset = _prepare(load_dataset("json", data_files=eval_path, split="train")) if eval_path else None

    use_bf16 = bool(config.get("bf16", False)) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = bool(config.get("fp16", False)) and torch.cuda.is_available() and not use_bf16

    metrics_config = config.get("metrics", {})
    metrics_callback = TrainingMetricsCallback(
        output_dir=run_output_dir,
        run_name="sft",
        train_size=len(train_dataset),
        eval_size=len(eval_dataset) if eval_dataset is not None else 0,
        config=config,
        min_delta=float(metrics_config.get("min_delta", 1e-4)),
        patience=int(metrics_config.get("patience", 2)),
    )

    training_args = SFTConfig(
        output_dir=run_output_dir,
        max_length=int(config.get("max_length", 512)),
        num_train_epochs=float(config.get("num_train_epochs", 3)),
        per_device_train_batch_size=int(config.get("per_device_train_batch_size", 16)),
        per_device_eval_batch_size=int(config.get("per_device_eval_batch_size", 16)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
        learning_rate=float(config.get("learning_rate", 2e-4)),
        logging_steps=int(config.get("logging_steps", 10)),
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="epoch",
        save_total_limit=int(config.get("save_total_limit", 2)),
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        assistant_only_loss=True,
        report_to="none",
        seed=int(config.get("seed", 42)),
        max_steps=max_steps,
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="eval_loss" if eval_dataset is not None else None,
    )

    trainer = SFTTrainer(
        model=config["model_name"],
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=build_lora_config(config),
        callbacks=[metrics_callback],
    )
    trainer.train()
    trainer.save_model(run_output_dir)
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], trust_remote_code=True)
    tokenizer.save_pretrained(run_output_dir)
    print(f"SFT 完成，LoRA 适配器已保存到: {run_output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT 训练")
    parser.add_argument("--config", default="configs/sft_qwen3_0.6b.yaml")
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--eval-file", default=None)
    parser.add_argument("--max-steps", type=int, default=-1, help="压测用：只跑指定步数后退出")
    parser.add_argument("--output-dir", default=None, help="覆盖配置中的输出目录")
    args = parser.parse_args()

    config = load_config(args.config)
    train(
        config,
        train_file=args.train_file,
        eval_file=args.eval_file,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
