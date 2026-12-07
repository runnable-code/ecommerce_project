"""生成 SFT 数据集。

样本模式（默认）：每个标签 20 条（17 条常规 + 3 条上下文），切分 14/3/3。
扩量模式：种子 + 槽位模板，按 group 切分，输出规模由 ``--per-label`` 控制。

最终训练文件只保留 ``prompt`` 与 ``completion`` 两个字段；分类、难度、来源等
信息写入 ``data/_internal/sft_manifest.jsonl``，不混入训练文件。
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from ..labels import LABELS
from ..schema import SFTRecord
from .paraphrase import DeepSeekParaphraser
from .seeds import CONTEXT_SEEDS, SEEDS
from .split import (
    assert_no_prompt_leakage,
    dedupe_records,
    split_by_group,
    split_fixed_per_label,
    stable_digest,
)
from .templates import iter_template_texts


def _seed_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for label in LABELS:
        seeds = [*SEEDS[label], *CONTEXT_SEEDS[label]]
        if len(seeds) != 20:
            raise ValueError(f"标签 {label.value} 的种子应为 20 条，实际 {len(seeds)} 条")
        for index, seed in enumerate(seeds):
            records.append(
                {
                    "prompt": seed.text,
                    "completion": label.value,
                    "label": label.value,
                    "group": f"seed:{label.value}:{seed.intent}:{index}",
                    "difficulty": seed.difficulty,
                    "source": "seed",
                }
            )
    return records


def _full_records(per_label: int, *, augment: bool = False) -> list[dict[str, Any]]:
    paraphraser = DeepSeekParaphraser() if augment else None
    if paraphraser is not None and not paraphraser.available:
        raise RuntimeError("启用了 --augment，但未配置 DEEPSEEK_API_KEY")

    records: list[dict[str, Any]] = []
    for label in LABELS:
        candidates: list[dict[str, Any]] = []
        for index, seed in enumerate([*SEEDS[label], *CONTEXT_SEEDS[label]]):
            candidates.append(
                {
                    "prompt": seed.text,
                    "completion": label.value,
                    "label": label.value,
                    "group": f"seed:{label.value}:{seed.intent}:{index}",
                    "difficulty": seed.difficulty,
                    "source": "seed",
                }
            )
        for item in iter_template_texts(label, limit=max(per_label * 4, 1000)):
            candidates.append(
                {
                    "prompt": item["text"],
                    "completion": label.value,
                    "label": label.value,
                    "group": f"{item['group']}:{label.value}",
                    "difficulty": item["difficulty"],
                    "source": "template",
                }
            )

        unique = dedupe_records(candidates)

        if len(unique) < per_label:
            if paraphraser is None:
                raise ValueError(
                    f"标签 {label.value} 只能生成 {len(unique)} 条唯一数据，少于目标 {per_label} 条；"
                    "请补充 templates.py 的模板/槽位，或加 --augment 并配置 DEEPSEEK_API_KEY"
                )

            seeds = [*SEEDS[label], *CONTEXT_SEEDS[label]]
            seed_texts = [seed.text for seed in seeds]
            needed = per_label - len(unique)
            variants_per_seed = max(3, math.ceil(needed / len(seed_texts)) + 2)
            variants = paraphraser.paraphrase(seed_texts, variants_per_seed)
            extra: list[dict[str, Any]] = []
            for seed in seeds:
                for variant in variants.get(seed.text, []):
                    extra.append(
                        {
                            "prompt": variant,
                            "completion": label.value,
                            "label": label.value,
                            "group": f"paraphrase:{label.value}:{seed.intent}",
                            "difficulty": seed.difficulty,
                            "source": "paraphrase",
                        }
                    )
            unique = dedupe_records([*unique, *extra])

        if len(unique) < per_label:
            raise ValueError(
                f"标签 {label.value} 扩量后仍只有 {len(unique)} 条唯一数据，少于目标 {per_label} 条"
            )

        # 种子优先保留，其余按稳定哈希排序，保证多次运行结果一致。
        seeds = [item for item in unique if item["source"] == "seed"]
        templates = [item for item in unique if item["source"] != "seed"]
        templates.sort(key=lambda item: stable_digest(item["prompt"]))
        selected = [*seeds, *templates][:per_label]
        records.extend(selected)
    return records


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(
    *,
    mode: str,
    per_label: int,
    output_dir: Path,
    internal_dir: Path,
    augment: bool = False,
) -> dict[str, int]:
    if mode == "sample":
        records = _seed_records()
        splits = split_fixed_per_label(records)
        suffix = "sample."
    elif mode == "full":
        records = _full_records(per_label, augment=augment)
        splits = split_by_group(records)
        suffix = ""
    else:
        raise ValueError(f"未知模式: {mode}")

    assert_no_prompt_leakage(splits)

    counts: dict[str, int] = {}
    manifest_rows: list[dict[str, Any]] = []
    for split, split_records in splits.items():
        ordered = sorted(split_records, key=lambda item: (item["label"], stable_digest(item["prompt"])))
        rows: list[dict[str, Any]] = []
        for index, record in enumerate(ordered, start=1):
            record_id = f"sft_{split}_{index:06d}"
            payload = SFTRecord(prompt=record["prompt"], completion=record["completion"])
            rows.append(payload.model_dump())
            manifest_rows.append(
                {
                    "id": record_id,
                    "split": split,
                    "label": record["label"],
                    "group": record["group"],
                    "difficulty": record["difficulty"],
                    "source": record["source"],
                    "prompt": record["prompt"],
                }
            )
        _write_jsonl(output_dir / f"{split}.{suffix}jsonl", rows)
        counts[split] = len(rows)

    _write_jsonl(internal_dir / "sft_manifest.jsonl", manifest_rows)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 SFT 数据集")
    parser.add_argument("--mode", choices=("sample", "full"), default="sample")
    parser.add_argument("--per-label", type=int, default=500, help="扩量模式下每个标签的样本数")
    parser.add_argument("--augment", action="store_true", help="模板不足时用 DeepSeek 改述扩量")
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--internal-dir", type=Path, default=Path("data/_internal"))
    args = parser.parse_args()

    counts = build(
        mode=args.mode,
        per_label=args.per_label,
        output_dir=args.output_dir,
        internal_dir=args.internal_dir,
        augment=args.augment,
    )
    total = sum(counts.values())
    print(f"SFT 生成完成：{counts}，合计 {total} 条")


if __name__ == "__main__":
    main()
