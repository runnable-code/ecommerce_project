"""生成 DPO 偏好数据集。

样本模式：10 个易混淆方向 × 6 条人工整理的 prompt，每个方向切 4/1/1。
扩量模式：在人工 prompt 基础上补充对应标签的模板问法，每个方向输出
``--per-direction`` 条，按 group 稳定切分。
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..schema import DPORecord
from .hard_negatives import DPO_PAIRS, DPOPairSpec
from .paraphrase import DeepSeekParaphraser
from .split import dedupe_records, stable_digest
from .templates import iter_template_texts


def _group_pairs() -> dict[tuple[str, str, str], list[DPOPairSpec]]:
    grouped: dict[tuple[str, str, str], list[DPOPairSpec]] = defaultdict(list)
    for pair in DPO_PAIRS:
        grouped[(pair.chosen.value, pair.rejected.value, pair.intent)].append(pair)
    return grouped


def _to_record(spec: DPOPairSpec, source: str, index: int) -> dict[str, Any]:
    return {
        "prompt": spec.prompt,
        "chosen": spec.chosen.value,
        "rejected": spec.rejected.value,
        "chosen_label": spec.chosen.value,
        "rejected_label": spec.rejected.value,
        "group": f"dpo:{spec.chosen.value}:{spec.rejected.value}:{spec.intent}",
        "difficulty": spec.difficulty,
        "source": source,
        "index": index,
    }


def _direction_records(
    grouped: dict[tuple[str, str, str], list[DPOPairSpec]],
    per_direction: int,
    *,
    augment: bool = False,
    excluded_prompts: set[str] | None = None,
) -> list[dict[str, Any]]:
    paraphraser = DeepSeekParaphraser() if augment else None
    if paraphraser is not None and not paraphraser.available:
        raise RuntimeError("启用了 --augment，但未配置 DEEPSEEK_API_KEY")

    records: list[dict[str, Any]] = []
    used_prompts: set[str] = set(excluded_prompts or set())

    for (chosen, rejected, intent), specs in sorted(grouped.items()):
        anchors = [
            _to_record(spec, "seed", index)
            for index, spec in enumerate(specs)
            if spec.prompt not in used_prompts
        ]
        if per_direction <= len(anchors):
            selected = anchors[:per_direction]
            used_prompts.update(item["prompt"] for item in selected)
            records.extend(selected)
            continue

        from ..labels import SkillCode

        candidates = [
            {
                "prompt": item["text"],
                "chosen": chosen,
                "rejected": rejected,
                "chosen_label": chosen,
                "rejected_label": rejected,
                "group": f"dpo:{chosen}:{rejected}:{intent}:{item['group']}",
                "difficulty": item["difficulty"],
                "source": "template",
            }
            for item in iter_template_texts(SkillCode(chosen), limit=max(per_direction * 4, 500))
            if item["text"] not in used_prompts
        ]
        unique = dedupe_records([*anchors, *candidates], key="prompt")

        if len(unique) < per_direction:
            if paraphraser is None:
                raise ValueError(
                    f"方向 {chosen}->{rejected} 只能生成 {len(unique)} 对，少于目标 {per_direction}；"
                    "请补充模板，或加 --augment 并配置 DEEPSEEK_API_KEY"
                )
            anchor_prompts = [item["prompt"] for item in anchors]
            if not anchor_prompts:
                raise ValueError(f"方向 {chosen}->{rejected} 没有可用的未占用 prompt 用于改述")
            needed = per_direction - len(unique)
            variants_per_prompt = max(3, math.ceil(needed / len(anchor_prompts)) + 2)
            variants = paraphraser.paraphrase(anchor_prompts, variants_per_prompt)
            extra = [
                {
                    "prompt": variant,
                    "chosen": chosen,
                    "rejected": rejected,
                    "chosen_label": chosen,
                    "rejected_label": rejected,
                    "group": f"dpo:{chosen}:{rejected}:{intent}:paraphrase",
                    "difficulty": "hard",
                    "source": "paraphrase",
                }
                for original in anchor_prompts
                for variant in variants.get(original, [])
                if variant not in used_prompts
            ]
            unique = dedupe_records([*unique, *extra], key="prompt")

        if len(unique) < per_direction:
            raise ValueError(f"方向 {chosen}->{rejected} 扩量后仍不足 {per_direction} 对")

        templates = [item for item in unique if item["source"] != "seed"]
        templates.sort(key=lambda item: stable_digest(item["prompt"]))
        selected = [*anchors, *templates][:per_direction]
        used_prompts.update(item["prompt"] for item in selected)
        records.extend(selected)
    return records


def _split_sample(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_direction: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_direction[str(record["group"])].append(record)

    result: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for direction, items in sorted(by_direction.items()):
        if len(items) != 6:
            raise ValueError(f"方向 {direction} 需要 6 条样本，实际 {len(items)} 条")
        ordered = sorted(items, key=lambda item: stable_digest(str(item["prompt"])))
        result["train"].extend(ordered[:4])
        result["dev"].append(ordered[4])
        result["test"].append(ordered[5])
    return result


def _split_full(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """按易混淆方向分层切分，保证每个方向都有 dev/test，且同一 prompt 不跨集。"""

    by_direction: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_direction[(record["chosen_label"], record["rejected_label"])].append(record)

    result: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for direction, items in sorted(by_direction.items()):
        by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in items:
            by_prompt[str(record["prompt"])].append(record)

        prompts = sorted(by_prompt, key=stable_digest)
        total = len(prompts)
        n_dev = max(1, round(total * 0.05))
        n_test = max(1, round(total * 0.05))
        n_train = max(0, total - n_dev - n_test)

        for index, prompt in enumerate(prompts):
            if index < n_train:
                split = "train"
            elif index < n_train + n_dev:
                split = "dev"
            else:
                split = "test"
            result[split].extend(by_prompt[prompt])

    return result


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_prompts(paths: list[str]) -> set[str]:
    prompts: set[str] = set()
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    prompts.add(json.loads(line)["prompt"])
    return prompts


def build(
    *,
    mode: str,
    per_direction: int,
    output_dir: Path,
    internal_dir: Path,
    augment: bool = False,
    exclude_files: list[str] | None = None,
) -> dict[str, int]:
    grouped = _group_pairs()
    excluded_prompts = _load_prompts(exclude_files or [])
    if mode == "sample":
        records = _direction_records(grouped, per_direction=6)
        splits = _split_sample(records)
        suffix = "sample."
    elif mode == "full":
        records = _direction_records(
            grouped,
            per_direction=per_direction,
            augment=augment,
            excluded_prompts=excluded_prompts,
        )
        splits = _split_full(records)
        suffix = ""
    else:
        raise ValueError(f"未知模式: {mode}")

    counts: dict[str, int] = {}
    manifest_rows: list[dict[str, Any]] = []
    for split, split_records in splits.items():
        ordered = sorted(split_records, key=lambda item: (item["chosen_label"], item["rejected_label"], stable_digest(item["prompt"])))
        rows: list[dict[str, Any]] = []
        for index, record in enumerate(ordered, start=1):
            record_id = f"dpo_{split}_{index:06d}"
            payload = DPORecord(prompt=record["prompt"], chosen=record["chosen"], rejected=record["rejected"]).validated_pair()
            rows.append(payload.model_dump())
            manifest_rows.append(
                {
                    "id": record_id,
                    "split": split,
                    "chosen_label": record["chosen_label"],
                    "rejected_label": record["rejected_label"],
                    "group": record["group"],
                    "difficulty": record["difficulty"],
                    "source": record["source"],
                    "prompt": record["prompt"],
                }
            )
        _write_jsonl(output_dir / f"{split}.{suffix}jsonl", rows)
        counts[split] = len(rows)

    _write_jsonl(internal_dir / "dpo_manifest.jsonl", manifest_rows)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 DPO 数据集")
    parser.add_argument("--mode", choices=("sample", "full"), default="sample")
    parser.add_argument("--per-direction", type=int, default=120, help="扩量模式下每个混淆方向的对数")
    parser.add_argument("--augment", action="store_true", help="模板不足时用 DeepSeek 改述扩量")
    parser.add_argument(
        "--exclude-file",
        action="append",
        default=[],
        help="排除这些 JSONL 中的 prompt，避免污染最终评测集；可重复传入",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/dpo"))
    parser.add_argument("--internal-dir", type=Path, default=Path("data/_internal"))
    args = parser.parse_args()

    counts = build(
        mode=args.mode,
        per_direction=args.per_direction,
        output_dir=args.output_dir,
        internal_dir=args.internal_dir,
        augment=args.augment,
        exclude_files=args.exclude_file,
    )
    total = sum(counts.values())
    print(f"DPO 生成完成：{counts}，合计 {total} 对")


if __name__ == "__main__":
    main()
