from integration.skill_arbiter import (
    SkillArbiter,
    arbitrate,
    build_arbitration_message,
    extract_current_text,
)


def test_agreement_uses_shared_skill():
    result = arbitrate("order_service", "order_service", jev_confidence=0.9, local_confidence=0.8)
    assert result.agreed is True
    assert result.skill_code == "order_service"


def test_both_none_means_no_preloaded_skill():
    result = arbitrate("none", "none")
    assert result.agreed is True
    assert result.skill_code is None


def test_disagreement_discards_both():
    result = arbitrate("order_service", "logistics_service")
    assert result.agreed is False
    assert result.skill_code is None
    message = build_arbitration_message(result)
    assert "order_service" in message
    assert "logistics_service" in message
    assert "弃用" in message


def test_confidence_threshold_forces_disagreement():
    result = arbitrate(
        "order_service",
        "order_service",
        jev_confidence=0.3,
        local_confidence=0.8,
        confidence_threshold=0.5,
    )
    assert result.agreed is False
    assert result.skill_code is None
    assert result.strategy == "llm_decide"


def test_high_confidence_local_overrides_jev_in_optional_mode():
    result = arbitrate(
        "logistics_service",
        "order_service",
        jev_confidence=0.95,
        local_confidence=0.96,
        local_primary=True,
    )
    assert result.skill_code == "order_service"
    assert result.agreed is False
    assert result.strategy == "local_primary"
    assert "主路由" in result.reason


def test_default_mode_does_not_let_high_confidence_local_override_jev():
    result = arbitrate(
        "logistics_service",
        "order_service",
        jev_confidence=0.95,
        local_confidence=0.96,
    )
    assert result.skill_code is None
    assert result.strategy == "llm_decide"


def test_low_confidence_agreement_goes_to_llm():
    # 真实双错样本：两个模型都判 logistics，gold 是 order，置信度 0.83/0.84。
    result = arbitrate(
        "logistics_service",
        "logistics_service",
        jev_confidence=0.83,
        local_confidence=0.84,
        confidence_threshold=0.85,
    )
    assert result.skill_code is None
    assert result.strategy == "llm_decide"


def test_fallback_to_jev_when_local_unavailable():
    result = arbitrate("order_service", None, fallback_to_jev=True)
    assert result.agreed is True
    assert result.skill_code == "order_service"
    assert "降级" in result.reason


def test_extract_current_text_supports_object_message():
    messages = [
        {"role": "USER", "type": "text", "content": {"text": "这个订单什么时候发货"}},
        {"role": "USER", "type": "object", "content": {"order_id": "ORDER_001"}},
    ]
    text = extract_current_text(messages)
    assert "这个订单什么时候发货" in text
    assert "ORDER_001" in text


class _FakeClient:
    def __init__(self, result=None, error=None):
        self._result = result
        self._error = error

    async def predict(self, text, context=None):
        if self._error is not None:
            raise self._error
        return self._result


def test_arbiter_client_failure_falls_back():
    import asyncio

    arbiter = SkillArbiter(_FakeClient(error=RuntimeError("timeout")), fallback_to_jev=True)
    result = asyncio.run(arbiter.decide("测试", "order_service"))
    assert result.skill_code == "order_service"
    assert "小模型调用失败" in result.reason
