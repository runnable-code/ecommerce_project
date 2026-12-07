"""LoRA + DPO 偏好训练。

前置条件：先完成 SFT，并把 SFT 的 LoRA 适配器路径写入配置的 ``sft_adapter_path``。
DPO 会以该适配器为策略模型；当 ``ref_model=None`` 时，TRL 会自动复制一份
冻结的 ``ref`` 适配器作为参考模型。

用法（在 skill_classifier 目录下）：
    PYTHONPATH=src python -m skill_classifier.training.train_dpo \
        --config configs/dpo_qwen3_0.6b.yaml
"""

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset, load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from ..prompts import SYSTEM_PROMPT
from .metrics import TrainingMetricsCallback


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _to_conversational(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
        ],
        "chosen": [{"role": "assistant", "content": example["chosen"]}],
        "rejected": [{"role": "assistant", "content": example["rejected"]}],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _prepare(dataset: Dataset) -> Dataset:
    return dataset.map(
        _to_conversational,
        remove_columns=dataset.column_names,
        desc="转换为 DPO chat 格式",
    )


def train(
    config: dict[str, Any],
    *,
    train_file: str | None = None,
    eval_file: str | None = None,
    max_steps: int = -1,
    output_dir: str | None = None,
    sft_adapter_path: str | None = None,
) -> None:
    train_path = train_file or config["train_file"]
    eval_path = eval_file or config.get("eval_file")
    run_output_dir = output_dir or config["output_dir"]
    adapter_path = sft_adapter_path or config["sft_adapter_path"]

    train_dataset = _prepare(load_dataset("json", data_files=train_path, split="train"))
    eval_dataset = _prepare(load_dataset("json", data_files=eval_path, split="train")) if eval_path else None

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        dtype=dtype,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=True)

    use_bf16 = dtype == torch.bfloat16

    metrics_config = config.get("metrics", {})
    metrics_callback = TrainingMetricsCallback(
        output_dir=run_output_dir,
        run_name="dpo",
        train_size=len(train_dataset),
        eval_size=len(eval_dataset) if eval_dataset is not None else 0,
        config=config,
        min_delta=float(metrics_config.get("min_delta", 1e-4)),
        patience=int(metrics_config.get("patience", 2)),
    )

    training_args = DPOConfig(
        output_dir=run_output_dir,
        beta=float(config.get("beta", 0.1)),
        # TRL 1.17+ 已移除 max_prompt_length / max_completion_length，
        # 只用 max_length 控制 prompt+completion 的总长度。
        max_length=int(config.get("max_length", 1024)),
        num_train_epochs=float(config.get("num_train_epochs", 1)),
        per_device_train_batch_size=int(config.get("per_device_train_batch_size", 8)),
        per_device_eval_batch_size=int(config.get("per_device_eval_batch_size", 8)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
        learning_rate=float(config.get("learning_rate", 5e-6)),
        logging_steps=int(config.get("logging_steps", 10)),
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="epoch",
        save_total_limit=int(config.get("save_total_limit", 2)),
        bf16=use_bf16,
        gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        report_to="none",
        seed=int(config.get("seed", 42)),
        max_steps=max_steps,
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="eval_loss" if eval_dataset is not None else None,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=[metrics_callback],
    )
    trainer.train()
    trainer.save_model(run_output_dir)
    tokenizer.save_pretrained(run_output_dir)
    print(f"DPO 完成，适配器已保存到: {run_output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA DPO 训练")
    parser.add_argument("--config", default="configs/dpo_qwen3_0.6b.yaml")
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--eval-file", default=None)
    parser.add_argument("--max-steps", type=int, default=-1, help="压测用：只跑指定步数后退出")
    parser.add_argument("--output-dir", default=None, help="覆盖配置中的输出目录")
    parser.add_argument("--sft-adapter", default=None, help="覆盖配置中的 SFT 适配器路径")
    args = parser.parse_args()

    config = load_config(args.config)
    train(
        config,
        train_file=args.train_file,
        eval_file=args.eval_file,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        sft_adapter_path=args.sft_adapter,
    )


if __name__ == "__main__":
    main()
