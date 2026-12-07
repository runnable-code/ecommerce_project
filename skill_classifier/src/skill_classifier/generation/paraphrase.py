"""可选的 LLM 改述扩量。

样本集不依赖本模块。扩量阶段如果模板覆盖不足（尤其是 policy_service 和 none），
可设置 ``DEEPSEEK_API_KEY`` 后运行 ``--augment``，用 LLM 对种子问法做同义改述。

注意：改述结果必须人工抽检，确认没有改变意图、没有新增业务事实。
"""

import json
import os
import re
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

_SYSTEM_PROMPT = (
    "你是中文数据增强助手。请为给定的电商客服用户问法生成语义相同、表达不同的中文改述。"
    "要求：1) 保持原始意图不变；2) 保留订单号、商品名、时间等关键信息；"
    "3) 不要新增原文没有的业务事实；4) 不要输出解释。"
    "只返回 JSON，格式为："
    '{"paraphrases": [{"original": "原句", "variants": ["改述1", "改述2"]}]}'
)


class DeepSeekParaphraser:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
    ):
        self._api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        self._base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self._model = model or os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL)
        self._timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def paraphrase(self, prompts: list[str], n: int) -> dict[str, list[str]]:
        if not self.available:
            raise RuntimeError("未配置 DEEPSEEK_API_KEY，无法使用 --augment")
        if n <= 0 or not prompts:
            return {}

        payload = {
            "model": self._model,
            "temperature": 0.8,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"prompts": prompts, "variants_per_prompt": n},
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        response = httpx.post(
            f"{self._base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self._timeout,
            trust_env=False,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return _parse_response(content, prompts)


def _parse_response(content: str, prompts: list[str]) -> dict[str, list[str]]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError:
        return {}

    items = data.get("paraphrases", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        return {}

    allowed = set(prompts)
    result: dict[str, list[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        original = str(item.get("original", "")).strip()
        if original not in allowed:
            continue
        variants = item.get("variants", [])
        if not isinstance(variants, list):
            continue
        cleaned = []
        for variant in variants:
            if isinstance(variant, str):
                variant = variant.strip()
                if variant and variant != original:
                    cleaned.append(variant)
        if cleaned:
            result[original] = list(dict.fromkeys(cleaned))
    return result
