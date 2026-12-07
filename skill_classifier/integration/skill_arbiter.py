"""技能码裁决：Jev 与小模型的一致性规则。

这个文件刻意写成独立模块，方便直接复制到 ``ai_service`` 的
``agent/harness/validator/`` 下使用，不依赖 skill_classifier 包。

规则：
- 两边技能码相同：直接使用该技能码。
- 两边技能码不同：两个都弃用，返回 None，由大模型结合用户消息自主分析。
- 小模型不可用：可配置降级为仅使用 Jev 的结果。
- 可选置信度阈值：任一方低于阈值时按“不一致”处理。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

VALID_SKILLS = {
    "product_service",
    "order_service",
    "logistics_service",
    "after_sales_service",
    "policy_service",
    "none",
}


@dataclass(frozen=True, slots=True)
class ArbitrationResult:
    skill_code: str | None
    agreed: bool
    jev_skill: str | None
    local_skill: str | None
    jev_confidence: float | None
    local_confidence: float | None
    reason: str
    strategy: str = "unknown"  # agreement | local_primary | llm_decide | fallback


def _normalize(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    return normalized if normalized in VALID_SKILLS else None


def _usable(skill: str | None) -> str | None:
    """``none`` 表示没有可预加载的技能，对上层返回 None。"""

    return None if skill in (None, "none") else skill


def arbitrate(
    jev_skill: str | None,
    local_skill: str | None,
    *,
    jev_confidence: float | None = None,
    local_confidence: float | None = None,
    confidence_threshold: float = 0.0,
    local_high_confidence: float = 0.9,
    local_primary: bool = False,
    fallback_to_jev: bool = False,
) -> ArbitrationResult:
    """JevK5 + 小模型裁决。

    设计依据（298 条独立测试集）：
    - 小模型单独 98.32%，JevK5 单独 93.96%；
    - 小模型 5 个错误中 4 个置信度 > 0.96，只有双错样本是 0.84；
    - 这 4 个高置信错误全部是 JevK5 的分歧样本；
      不一致的 21 条里，小模型对 80.95%，JevK5 只对 19.05%。

    关键结论：小模型的置信度不可靠，JevK5 的“分歧信号”比小模型的置信度
    更能发现小模型的高置信错误。因此默认 local_primary=False，保留原始设计：

    1. 两模型一致：采用共同结果；但任一方置信度低于阈值时仍交给大模型
       （用于捕捉“双错”样本）；
    2. 两模型不一致：两个结果都弃用，由大模型自主分析；
    3. 可选 local_primary=True：小模型置信度 >= local_high_confidence 时
       直接采用小模型，降低 LLM 调用；但 298 条测试集上会漏掉 4 个高置信
       小模型错误，oracle 98.66% vs 默认规则的 99.66%。
    """

    jev = _normalize(jev_skill)
    local = _normalize(local_skill)

    if local is None and fallback_to_jev:
        return ArbitrationResult(
            skill_code=_usable(jev),
            agreed=True,
            jev_skill=jev,
            local_skill=None,
            jev_confidence=jev_confidence,
            local_confidence=local_confidence,
            reason="小模型不可用，已降级为仅使用 Jev 结果",
            strategy="fallback",
        )

    # 可选低成本模式：小模型高置信时直接采用。
    # 默认关闭，因为测试集上 4/5 个小模型错误都是高置信且被该规则漏掉的。
    if (
        local_primary
        and local is not None
        and local_confidence is not None
        and local_confidence >= local_high_confidence
    ):
        return ArbitrationResult(
            skill_code=_usable(local),
            agreed=(jev == local),
            jev_skill=jev,
            local_skill=local,
            jev_confidence=jev_confidence,
            local_confidence=local_confidence,
            reason=(
                f"小模型置信度 {local_confidence:.3f} >= {local_high_confidence:.3f}，"
                "按主路由优先采用小模型"
            ),
            strategy="local_primary",
        )

    if confidence_threshold > 0 and (
        (jev_confidence is not None and jev_confidence < confidence_threshold)
        or (local_confidence is not None and local_confidence < confidence_threshold)
    ):
        return ArbitrationResult(
            skill_code=None,
            agreed=False,
            jev_skill=jev,
            local_skill=local,
            jev_confidence=jev_confidence,
            local_confidence=local_confidence,
            reason="至少一方置信度低于阈值，按不一致处理",
            strategy="llm_decide",
        )

    if jev == local:
        return ArbitrationResult(
            skill_code=_usable(jev),
            agreed=True,
            jev_skill=jev,
            local_skill=local,
            jev_confidence=jev_confidence,
            local_confidence=local_confidence,
            reason="Jev 与小模型判定一致",
            strategy="agreement",
        )

    return ArbitrationResult(
        skill_code=None,
        agreed=False,
        jev_skill=jev,
        local_skill=local,
        jev_confidence=jev_confidence,
        local_confidence=local_confidence,
        reason="Jev 与小模型判定不一致，两个技能码均弃用",
        strategy="llm_decide",
    )


def build_arbitration_message(result: ArbitrationResult) -> str:
    """生成注入给大模型的 SystemMessage 内容。"""

    switch_hint = "若该技能的工具与用户问题不匹配，请立即调用 load_skill 切换技能。"

    if result.strategy == "local_primary":
        if result.skill_code is not None:
            return (
                f"小模型高置信判定技能为 {result.skill_code}"
                f"（置信度 {result.local_confidence}）；"
                f"JevK5 判定为 {result.jev_skill or 'none'}"
                f"（置信度 {result.jev_confidence}）。"
                f"按主路由策略采用小模型结果。{switch_hint}"
            )
        return (
            f"小模型高置信判定本轮不需要预加载技能（none，"
            f"置信度 {result.local_confidence}）。"
            "如果用户实际是在咨询电商业务，请调用 load_skill 重新选择技能。"
        )

    if result.strategy == "agreement":
        if result.skill_code is not None:
            return (
                f"JevK5 与小模型一致判定技能为 {result.skill_code}，"
                f"已按该技能加载规则。{switch_hint}"
            )
        return "JevK5 与小模型一致判定本轮不需要预加载技能（none：寒暄、非电商或信息不足）。"

    if result.strategy == "fallback":
        if result.skill_code is not None:
            return (
                f"小模型不可用，已降级使用 JevK5 判定结果 {result.skill_code}。"
                f"{switch_hint}"
            )
        return "小模型不可用，JevK5 判定本轮不需要预加载技能。"

    return (
        f"JevK5 判定为 {result.jev_skill or 'none'}"
        f"（置信度 {result.jev_confidence}），"
        f"小模型判定为 {result.local_skill or 'none'}"
        f"（置信度 {result.local_confidence}），"
        f"两者不一致或置信度不足（原因：{result.reason}）。"
        "两个技能码均已弃用，请你结合用户最新消息自主分析最合适的领域，"
        "可以调用 load_skill 选择任意技能；小模型历史准确率更高，但不要盲从任何一方。"
    )


def extract_current_text(messages: list[dict[str, Any]]) -> str:
    """把 ai_service 的当前轮消息列表拼成小模型输入文本。"""

    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if message.get("type") == "text":
            parts.append(str(content.get("text", "")))
        else:
            parts.append("该消息是一个对象结构:\n" + json.dumps(content, ensure_ascii=False))
    return "\n".join(parts)


class SkillClassifierClient:
    """调用独立部署的小模型推理服务。"""

    def __init__(self, base_url: str, internal_token: str, *, timeout: float = 2.0):
        self._base_url = base_url.rstrip("/")
        self._internal_token = internal_token
        self._timeout = timeout

    async def predict(self, text: str, context: str | None = None) -> dict[str, Any]:
        headers = {"X-Internal-Service-Token": self._internal_token}
        payload: dict[str, Any] = {"text": text}
        if context:
            payload["context"] = context
        async with httpx.AsyncClient(timeout=self._timeout, trust_env=False) as client:
            response = await client.post(
                f"{self._base_url}/internal/v1/skill/predict",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            return response.json()


class SkillArbiter:
    """组合 Jev 与小模型，返回最终技能码裁决。"""

    def __init__(
        self,
        client: SkillClassifierClient,
        *,
        confidence_threshold: float = 0.0,
        local_high_confidence: float = 0.9,
        local_primary: bool = False,
        fallback_to_jev: bool = True,
    ):
        self._client = client
        self._confidence_threshold = confidence_threshold
        self._local_high_confidence = local_high_confidence
        self._local_primary = local_primary
        self._fallback_to_jev = fallback_to_jev

    async def decide(
        self,
        text: str,
        jev_skill: str | None,
        *,
        context: str | None = None,
        jev_confidence: float | None = None,
    ) -> ArbitrationResult:
        try:
            prediction = await self._client.predict(text, context)
        except Exception as exc:  # 网络/服务异常统一降级，不阻塞主流程
            return ArbitrationResult(
                skill_code=_usable(_normalize(jev_skill)) if self._fallback_to_jev else None,
                agreed=self._fallback_to_jev,
                jev_skill=_normalize(jev_skill),
                local_skill=None,
                jev_confidence=jev_confidence,
                local_confidence=None,
                reason=f"小模型调用失败：{type(exc).__name__}",
                strategy="fallback" if self._fallback_to_jev else "llm_decide",
            )

        return arbitrate(
            jev_skill,
            prediction.get("skill_code"),
            jev_confidence=jev_confidence,
            local_confidence=prediction.get("confidence"),
            confidence_threshold=self._confidence_threshold,
            local_high_confidence=self._local_high_confidence,
            local_primary=self._local_primary,
            fallback_to_jev=self._fallback_to_jev,
        )
