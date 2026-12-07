"""去重与数据切分。

切分按 ``group`` 而不是单条记录进行，避免同一模板/同一问法的近似重复
同时出现在训练集和测试集，导致评估虚高。
"""

import hashlib
import re
from collections import defaultdict
from typing import Any, Iterable


def normalize_text(text: str) -> str:
    """用于去重和稳定排序的文本归一化。"""

    return re.sub(r"\s+", " ", text).strip()


def stable_digest(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def dedupe_records(records: Iterable[dict[str, Any]], key: str = "prompt") -> list[dict[str, Any]]:
    seen: set[str] = set()
    output: list[dict[str, Any]] = []
    for record in records:
        normalized = normalize_text(str(record[key]))
        if normalized in seen:
            continue
        seen.add(normalized)
        output.append(record)
    return output


def split_fixed_per_label(
    records: Iterable[dict[str, Any]],
    *,
    label_key: str = "label",
    train_per_label: int = 14,
    dev_per_label: int = 3,
    test_per_label: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """样本集使用：每个标签精确切出 train/dev/test，按 prompt 哈希稳定排序。"""

    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_label[str(record[label_key])].append(record)

    result: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for label, items in sorted(by_label.items()):
        expected = train_per_label + dev_per_label + test_per_label
        if len(items) != expected:
            raise ValueError(f"标签 {label} 需要 {expected} 条，实际 {len(items)} 条")

        ordered = sorted(items, key=lambda item: stable_digest(str(item["prompt"])))
        result["train"].extend(ordered[:train_per_label])
        result["dev"].extend(ordered[train_per_label:train_per_label + dev_per_label])
        result["test"].extend(ordered[train_per_label + dev_per_label:])
    return result


def split_by_group(
    records: Iterable[dict[str, Any]],
    *,
    label_key: str = "label",
    group_key: str = "group",
    train_ratio: float = 0.85,
    dev_ratio: float = 0.075,
) -> dict[str, list[dict[str, Any]]]:
    """扩量集使用：按标签和 group 做稳定切分。"""

    if not 0 < train_ratio < 1 or not 0 <= dev_ratio < 1 or train_ratio + dev_ratio >= 1:
        raise ValueError("切分比例不合法")

    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_label[str(record[label_key])].append(record)

    result: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for label, items in sorted(by_label.items()):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in items:
            groups[str(record[group_key])].append(record)

        total = len(items)
        target_train = max(1, round(total * train_ratio))
        target_dev = max(1, round(total * dev_ratio))
        target_test = max(1, total - target_train - target_dev)
        target_train = total - target_dev - target_test

        # 组按“小到大 + 稳定哈希”排序，优先用小组合填 dev/test，
        # 保证每个标签都有评估样本，同时不拆散同一组的近似重复。
        ordered_groups = sorted(groups.items(), key=lambda item: (len(item[1]), stable_digest(item[0])))
        remaining = list(ordered_groups)
        buckets: dict[str, list[dict[str, Any]]] = {"dev": [], "test": []}
        for split, target in (("dev", target_dev), ("test", target_test)):
            index = 0
            while index < len(remaining) and len(buckets[split]) < target:
                _, group_items = remaining[index]
                if len(buckets[split]) + len(group_items) <= target or not buckets[split]:
                    buckets[split].extend(group_items)
                    remaining.pop(index)
                else:
                    index += 1

        for _, group_items in remaining:
            result["train"].extend(group_items)
        result["dev"].extend(buckets["dev"])
        result["test"].extend(buckets["test"])
    return result


def assert_no_prompt_leakage(splits: dict[str, list[dict[str, Any]]]) -> None:
    """断言同一 prompt 不会跨 split 出现。"""

    seen: dict[str, str] = {}
    for split, records in splits.items():
        for record in records:
            key = normalize_text(str(record["prompt"]))
            if key in seen:
                raise AssertionError(f"prompt 泄漏：{key!r} 同时出现在 {seen[key]} 和 {split}")
            seen[key] = split
