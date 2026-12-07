"""在测试集上评估技能码分类效果。

输出整体准确率、Macro-F1、每类 P/R/F1、混淆矩阵和错误样本清单。
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..inference.predictor import SkillPredictor
from ..labels import LABELS


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def compute_metrics(y_true: list[str], y_pred: list[str], prompts: list[str]) -> dict[str, Any]:
    labels = [label.value for label in LABELS]
    total = len(y_true)
    if total == 0:
        raise ValueError("测试集为空")
    accuracy = sum(1 for true, pred in zip(y_true, y_pred, strict=True) if true == pred) / total

    per_class: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = sum(1 for true, pred in zip(y_true, y_pred, strict=True) if true == label and pred == label)
        fp = sum(1 for true, pred in zip(y_true, y_pred, strict=True) if true != label and pred == label)
        fn = sum(1 for true, pred in zip(y_true, y_pred, strict=True) if true == label and pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    macro_f1 = sum(item["f1"] for item in per_class.values()) / len(labels)

    confusion: dict[str, dict[str, int]] = {label: {pred: 0 for pred in labels} for label in labels}
    for true, pred in zip(y_true, y_pred, strict=True):
        confusion[true][pred] += 1

    errors = [
        {"prompt": prompt, "expected": true, "predicted": pred}
        for prompt, true, pred in zip(prompts, y_true, y_pred, strict=True)
        if true != pred
    ]

    return {
        "total": total,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "predicted_distribution": dict(Counter(y_pred)),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="评估技能码小模型")
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--test-file", default="data/sft/test.jsonl")
    parser.add_argument("--output", default="outputs/eval_report.json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    predictor = SkillPredictor(
        base_model=args.base_model,
        adapter_path=args.adapter,
        device=args.device,
    )
    rows = load_jsonl(args.test_file)
    prompts = [row["prompt"] for row in rows]
    y_true = [row["completion"] for row in rows]
    predictions = [predictor.predict(prompt) for prompt in prompts]
    y_pred = [prediction.skill_code for prediction in predictions]

    report = compute_metrics(y_true, y_pred, prompts)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    predictions_path = output_path.with_name(f"{output_path.stem}_predictions.jsonl")
    with predictions_path.open("w", encoding="utf-8", newline="\n") as file:
        for prompt, expected, prediction in zip(prompts, y_true, predictions, strict=True):
            file.write(
                json.dumps(
                    {
                        "prompt": prompt,
                        "expected": expected,
                        "predicted": prediction.skill_code,
                        "confidence": prediction.confidence,
                        "raw_text": prediction.raw_text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"准确率: {report['accuracy']:.4f}  Macro-F1: {report['macro_f1']:.4f}")
    print(f"报告已写入: {output_path}")
    print(f"预测明细已写入: {predictions_path}")


if __name__ == "__main__":
    main()
