"""阿里云 JevK5 客户端：APPCODE 调 /v1/systemone，兼容 get_jev_client 的调用方式。"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Mapping

import httpx


@dataclass(slots=True)
class JevK5Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class JevK5Response:
    answers: dict[str, Any] = field(default_factory=dict)
    choices: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, Any] = field(default_factory=dict)
    nouls: dict[str, Any] = field(default_factory=dict)
    usage: JevK5Usage = field(default_factory=JevK5Usage)
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class JevK5Client:
    """JevK5 的最小异步客户端，只实现项目里用到的 system_one 子集。"""

    def __init__(
        self,
        appcode: str,
        base_url: str,
        model: str,
        timeout: float = 30.0,
    ):
        if not appcode:
            raise ValueError("JEVK5_APPCODE 不能为空")

        self.model = model
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"APPCODE {appcode}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
            trust_env=False,
        )

    async def __aenter__(self) -> "JevK5Client":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._client.aclose()

    async def system_one(
        self,
        *,
        state: Any,
        questions: Mapping[str, Any],
        model: str | None = None,
        **_: Any,
    ) -> JevK5Response:
        payload = {
            "model": model or self.model,
            "state": _flatten_state(state),
            "questions": {
                name: question.model_dump(exclude_none=True)
                if hasattr(question, "model_dump")
                else question
                for name, question in questions.items()
            },
        }

        last_error: Exception | None = None

        for attempt in range(3):
            try:
                response = await self._client.post("/v1/systemone", json=payload)
                response.raise_for_status()
                return _parse_response(response.json(), payload["model"])

            except httpx.HTTPStatusError as exc:
                last_error = exc
                if exc.response.status_code not in {429, 500, 502, 503, 504}:
                    raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc

            if attempt < 2:
                await asyncio.sleep(2 ** attempt)

        raise RuntimeError(f"JevK5 调用失败: {last_error}") from last_error


def _flatten_state(state: Any) -> str:
    """JevK5 的 state 用纯文本；把 messages / dict 统一转成字符串。"""
    if isinstance(state, str):
        return state

    if isinstance(state, list):
        lines = []
        for item in state:
            if not isinstance(item, dict):
                lines.append(str(item))
                continue

            content = item.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)

            lines.append(f"{item.get('role', 'user')}: {content}")

        return "\n".join(lines)

    return json.dumps(state, ensure_ascii=False)


def _unwrap_body(body: dict[str, Any]) -> dict[str, Any]:
    """兼容阿里云网关可能的外层包装。"""
    if "answers" in body or "choices" in body:
        return body

    for key in ("data", "showapi_res_body", "result"):
        nested = body.get(key)
        if isinstance(nested, dict) and (
            "answers" in nested or "choices" in nested
        ):
            return nested

    return body


def _parse_response(body: dict[str, Any], model: str) -> JevK5Response:
    outer = body
    body = _unwrap_body(body)

    answers = body.get("answers") or body.get("choices") or {}
    if not isinstance(answers, dict):
        raise ValueError(
            f"JevK5 返回格式异常: {json.dumps(outer, ensure_ascii=False)[:500]}"
        )

    choices: dict[str, Any] = {}
    scores: dict[str, Any] = {}
    nouls: dict[str, Any] = {}

    for name, answer in answers.items():
        if not isinstance(answer, dict):
            continue

        answer_type = answer.get("type")

        if answer_type == "choice" or (
            "choice" in answer and answer_type is None
        ):
            choices[name] = SimpleNamespace(
                choice=answer.get("choice"),
                confidence=float(answer.get("confidence") or 0.0),
                probabilities=answer.get("probabilities") or {},
            )

        elif answer_type == "score" or (
            "score" in answer and answer_type is None
        ):
            scores[name] = SimpleNamespace(
                score=float(answer.get("score") or 0.0),
                confidence=float(answer.get("confidence") or 0.0),
                probabilities=answer.get("probabilities") or {},
            )

        elif answer_type == "noul" or (
            "noul" in answer and answer_type is None
        ):
            nouls[name] = SimpleNamespace(
                noul=float(answer.get("noul") or 0.0)
            )

    usage_raw = body.get("usage") or outer.get("usage") or {}
    usage = JevK5Usage(
        input_tokens=int(usage_raw.get("input_tokens") or 0),
        output_tokens=int(usage_raw.get("output_tokens") or 0),
    )

    return JevK5Response(
        answers=answers,
        choices=choices,
        scores=scores,
        nouls=nouls,
        usage=usage,
        model=body.get("model") or outer.get("model") or model,
        raw=outer,
    )
