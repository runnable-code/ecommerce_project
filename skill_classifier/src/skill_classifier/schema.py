"""数据集记录格式校验。"""

from pydantic import BaseModel, Field, field_validator

from .labels import LABELS


class SFTRecord(BaseModel):
    """监督微调样本：一条用户输入对应一个技能码。"""

    prompt: str = Field(min_length=1)
    completion: str = Field(min_length=1)

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt 不能为空")
        return value

    @field_validator("completion")
    @classmethod
    def completion_is_label(cls, value: str) -> str:
        value = value.strip()
        if value not in LABELS:
            raise ValueError(f"completion 必须是合法技能码，实际为: {value!r}")
        return value


class DPORecord(BaseModel):
    """偏好样本：同一 prompt 下，chosen 比 rejected 更合适。"""

    prompt: str = Field(min_length=1)
    chosen: str = Field(min_length=1)
    rejected: str = Field(min_length=1)

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt 不能为空")
        return value

    @field_validator("chosen", "rejected")
    @classmethod
    def label_is_valid(cls, value: str) -> str:
        value = value.strip()
        if value not in LABELS:
            raise ValueError(f"标签必须是合法技能码，实际为: {value!r}")
        return value

    def validated_pair(self) -> "DPORecord":
        if self.chosen == self.rejected:
            raise ValueError("chosen 与 rejected 不能相同")
        return self
