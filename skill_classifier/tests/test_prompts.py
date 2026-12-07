from skill_classifier.labels import LABELS
from skill_classifier.prompts import SYSTEM_PROMPT, build_messages, build_prompt


def test_system_prompt_contains_every_label():
    for label in LABELS:
        assert label.value in SYSTEM_PROMPT


def test_build_prompt_without_context():
    assert build_prompt("  我的快递到哪了  ") == "我的快递到哪了"


def test_build_prompt_with_context():
    prompt = build_prompt("那这个呢", "上一轮客服：请问您要查哪笔订单？")
    assert "对话上下文" in prompt
    assert "上一轮客服" in prompt
    assert "当前用户消息" in prompt


def test_build_messages_has_system_and_user():
    messages = build_messages("你好")
    assert [message["role"] for message in messages] == ["system", "user"]
