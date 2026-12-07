import json
from collections import Counter
from pathlib import Path

import pytest

from skill_classifier.labels import LABELS
from skill_classifier.schema import DPORecord, SFTRecord

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_sft_sample_counts_and_schema():
    splits = {split: load_jsonl(DATA_DIR / "sft" / f"{split}.sample.jsonl") for split in ("train", "dev", "test")}
    assert {split: len(rows) for split, rows in splits.items()} == {"train": 84, "dev": 18, "test": 18}

    for rows in splits.values():
        for row in rows:
            SFTRecord.model_validate(row)
        assert set(Counter(row["completion"] for row in rows)) == {label.value for label in LABELS}


def test_sft_no_prompt_leakage():
    seen: set[str] = set()
    for split in ("train", "dev", "test"):
        for row in load_jsonl(DATA_DIR / "sft" / f"{split}.sample.jsonl"):
            assert row["prompt"] not in seen, f"prompt 泄漏: {row['prompt']}"
            seen.add(row["prompt"])


def test_dpo_sample_counts_and_schema():
    splits = {split: load_jsonl(DATA_DIR / "dpo" / f"{split}.sample.jsonl") for split in ("train", "dev", "test")}
    assert {split: len(rows) for split, rows in splits.items()} == {"train": 40, "dev": 10, "test": 10}

    for rows in splits.values():
        for row in rows:
            DPORecord.model_validate(row).validated_pair()


def test_dpo_no_prompt_leakage():
    seen: set[str] = set()
    for split in ("train", "dev", "test"):
        for row in load_jsonl(DATA_DIR / "dpo" / f"{split}.sample.jsonl"):
            assert row["prompt"] not in seen, f"prompt 泄漏: {row['prompt']}"
            seen.add(row["prompt"])


def test_dpo_rejects_same_label():
    with pytest.raises(ValueError):
        DPORecord(prompt="测试", chosen="order_service", rejected="order_service").validated_pair()


FULL_SFT = DATA_DIR / "sft" / "train.jsonl"
FULL_DPO = DATA_DIR / "dpo" / "train.jsonl"
full_data_available = pytest.mark.skipif(
    not (FULL_SFT.exists() and FULL_DPO.exists()),
    reason="全量数据集尚未生成",
)


@full_data_available
def test_sft_full_counts_and_balanced_split():
    splits = {split: load_jsonl(DATA_DIR / "sft" / f"{split}.jsonl") for split in ("train", "dev", "test")}
    counts_by_split = {split: len(rows) for split, rows in splits.items()}
    assert sum(counts_by_split.values()) == 4002
    assert 3350 <= counts_by_split["train"] <= 3450
    assert 280 <= counts_by_split["dev"] <= 320
    assert 280 <= counts_by_split["test"] <= 320

    for split, rows in splits.items():
        for row in rows:
            SFTRecord.model_validate(row)
        counts = Counter(row["completion"] for row in rows)
        assert set(counts) == {label.value for label in LABELS}
        if split in {"dev", "test"}:
            assert min(counts.values()) >= 45, f"{split} 每类至少 45 条，实际 {counts}"


@full_data_available
def test_sft_full_no_prompt_leakage():
    seen: dict[str, str] = {}
    for split in ("train", "dev", "test"):
        for row in load_jsonl(DATA_DIR / "sft" / f"{split}.jsonl"):
            assert row["prompt"] not in seen or seen[row["prompt"]] == split, f"prompt 泄漏: {row['prompt']}"
            seen[row["prompt"]] = split


@full_data_available
def test_dpo_full_counts_and_stratified_split():
    splits = {split: load_jsonl(DATA_DIR / "dpo" / f"{split}.jsonl") for split in ("train", "dev", "test")}
    counts_by_split = {split: len(rows) for split, rows in splits.items()}
    assert sum(counts_by_split.values()) == 1500
    assert 1300 <= counts_by_split["train"] <= 1380
    assert 70 <= counts_by_split["dev"] <= 90
    assert 70 <= counts_by_split["test"] <= 90

    for rows in splits.values():
        for row in rows:
            DPORecord.model_validate(row).validated_pair()

    total_by_direction: Counter[tuple[str, str]] = Counter()
    for split in ("train", "dev", "test"):
        directions = Counter((row["chosen"], row["rejected"]) for row in splits[split])
        assert len(directions) == 10, f"{split} 应覆盖 10 个易混淆方向"
        total_by_direction.update(directions)
    assert set(total_by_direction.values()) == {150}, f"每个方向应有 150 对: {total_by_direction}"


@full_data_available
def test_dpo_full_no_prompt_leakage():
    seen: dict[str, str] = {}
    for split in ("train", "dev", "test"):
        for row in load_jsonl(DATA_DIR / "dpo" / f"{split}.jsonl"):
            assert row["prompt"] not in seen or seen[row["prompt"]] == split, f"prompt 泄漏: {row['prompt']}"
            seen[row["prompt"]] = split
