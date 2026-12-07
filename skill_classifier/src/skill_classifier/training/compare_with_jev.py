"""在独立测试集上对比 Jev、小模型与“一致才使用”的裁决规则。

输出：
- ``jev_predictions.jsonl``：Jev 对每条测试样本的技能码和置信度（带缓存）
- ``router_comparison.json``：汇总指标
- ``router_comparison_details.jsonl``：逐样本的 Jev / 小模型 / 分支结果

关键指标：
- Jev 单独准确率、小模型单独准确率
- 一致率、一致分支准确率、双错率
- 不一致分支上 Jev / 小模型 / oracle 的准确率
- 不同置信度阈值下，“一致才用、不一致交给大模型”的模拟准确率
"""

import argparse
import asyncio
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
from typesafe_sdk import AsyncTypeSafeClient, Choice, Noul, Score

from ..labels import LABEL_DESCRIPTIONS, LABELS

SKILL_OPTIONS = {
    "product_service": "商品搜索、商品详情、规格、价格和实时库存",
    "order_service": "订单列表、订单详情、订单状态、金额及取消订单/修改地址页面跳转",
    "logistics_service": "具体订单的发货状态、承运公司、运单号和物流轨迹",
    "after_sales_service": "用户实际售后申请记录、处理进度及申请售后页面跳转",
    "policy_service": "七天无理由退货及平台通用售后规则说明",
    "none": "日常礼貌寒暄、打招呼或与电商无关的话题",
}
THRESHOLDS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)

ROUTER_SYSTEM_PROMPT = (
    "你是电商平台的客服技能码分类器。请根据用户当前消息，从下列技能码中选择唯一一个最匹配的标签。\n"
    + "\n".join(f"- {label.value}: {LABEL_DESCRIPTIONS[label]}" for label in LABELS)
    + "\n判定规则：具体业务对象优先于通用规则；实际售后申请归 after_sales_service，"
      "平台通用规则归 policy_service；订单状态/取消/改地址归 order_service，"
      "物流进度/运单/配送异常归 logistics_service；寒暄/非电商/信息不足归 none。\n"
      '只返回 JSON，格式为 {"skill_code": "...", "confidence": 0.0}，'
      "confidence 是 0 到 1 的置信度。"
)

OPENROUTER_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "skill_route",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "skill_code": {
                    "type": "string",
                    "enum": [label.value for label in LABELS],
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["skill_code", "confidence"],
            "additionalProperties": False,
        },
    },
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize(value: str | None) -> str:
    return value if value in SKILL_OPTIONS else "none"


async def predict_jev(
    client: AsyncTypeSafeClient,
    prompt: str,
    semaphore: asyncio.Semaphore,
    retries: int = 3,
    request_timeout: float = 30.0,
) -> dict[str, Any]:
    messages = [{"role": "USER", "type": "text", "content": {"text": prompt}}]
    async with semaphore:
        for attempt in range(retries):
            try:
                response = await asyncio.wait_for(
                    client.system_one(
                        state=messages,
                        questions={
                            "skill": Choice(
                                instructions="用户最新问题属于哪个电商客服领域？",
                                criteria=SKILL_OPTIONS,
                            ),
                            "anger": Score(
                                instructions="买家的情绪焦急或愤怒程度如何？",
                                criteria=[
                                    "平静正常的业务咨询",
                                    "有些焦急或催促",
                                    "非常愤怒、投诉或强烈不满",
                                ],
                            ),
                            "handoff": Noul(
                                instructions="买家明确要求转接人工客服，或遇到严重交易争议需人工介入",
                                criteria={
                                    "true": "明确要求转人工，或存在严重交易争议需要人工介入",
                                    "false": "没有明确要求转人工，也不属于严重交易争议",
                                },
                            ),
                        },
                    ),
                    timeout=request_timeout,
                )
                answer = response.choices["skill"]
                return {
                    "prompt": prompt,
                    "jev_skill": normalize(answer.choice),
                    "jev_confidence": float(answer.confidence),
                }
            except Exception as exc:
                if attempt == retries - 1:
                    return {
                        "prompt": prompt,
                        "jev_skill": None,
                        "jev_confidence": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                await asyncio.sleep(2**attempt)
    return {"prompt": prompt, "jev_skill": None, "jev_confidence": None, "error": "unreachable"}


def _parse_router_content(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    for label in LABELS:
        if label.value in text:
            return {"skill_code": label.value, "confidence": 0.5}
    return {"skill_code": "none", "confidence": 0.0}


async def predict_openrouter(
    client: httpx.AsyncClient,
    prompt: str,
    semaphore: asyncio.Semaphore,
    *,
    model: str,
    retries: int = 3,
    request_timeout: float = 30.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 64,
        "response_format": OPENROUTER_RESPONSE_FORMAT,
    }
    async with semaphore:
        for attempt in range(retries):
            try:
                response = await asyncio.wait_for(
                    client.post("/chat/completions", json=payload),
                    timeout=request_timeout,
                )
                response.raise_for_status()
                body = response.json()
                content = body["choices"][0]["message"]["content"]
                data = _parse_router_content(content)
                return {
                    "prompt": prompt,
                    "jev_skill": normalize(data.get("skill_code")),
                    "jev_confidence": float(data.get("confidence", 0.5)),
                }
            except Exception as exc:
                if attempt == retries - 1:
                    return {
                        "prompt": prompt,
                        "jev_skill": None,
                        "jev_confidence": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                await asyncio.sleep(2**attempt)
    return {"prompt": prompt, "jev_skill": None, "jev_confidence": None, "error": "unreachable"}


async def collect_openrouter(
    prompts: list[str],
    cache_path: Path,
    *,
    concurrency: int,
    request_timeout: float,
    model: str,
) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        cache = {row["prompt"]: row for row in load_jsonl(cache_path)}
        print(f"已加载 OpenRouter Jev 缓存: {len(cache)} 条")

    missing = [prompt for prompt in prompts if cache.get(prompt, {}).get("jev_skill") is None]
    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    print(f"待调用 OpenRouter Jev: {len(missing)} / {len(prompts)} 条，并发={concurrency}")
    print(f"base_url={base_url}, model={model}, request_timeout={request_timeout}s")
    if not api_key:
        raise RuntimeError("未设置 OPENROUTER_API_KEY。请先 export OPENROUTER_API_KEY=...")

    if missing:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost",
            "X-Title": "skill-classifier",
        }
        async with httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=request_timeout,
            trust_env=False,
        ) as client:
            semaphore = asyncio.Semaphore(concurrency)
            tasks = [
                asyncio.create_task(
                    predict_openrouter(
                        client,
                        prompt,
                        semaphore,
                        model=model,
                        request_timeout=request_timeout,
                    )
                )
                for prompt in missing
            ]
            results = []
            for index, task in enumerate(asyncio.as_completed(tasks), start=1):
                result = await task
                results.append(result)
                if index % 20 == 0 or index == len(tasks):
                    errors = sum(1 for item in results if item.get("jev_skill") is None)
                    print(f"  OpenRouter Jev 进度: {index}/{len(tasks)}，失败 {errors}")
        for result in results:
            cache[result["prompt"]] = result

    write_jsonl(cache_path, [cache[prompt] for prompt in prompts if prompt in cache])
    errors = sum(1 for prompt in prompts if cache.get(prompt, {}).get("jev_skill") is None)
    print(f"OpenRouter Jev 调用完成，失败 {errors} 条，缓存写入: {cache_path}")
    return cache


def _jev_questions() -> dict[str, Any]:
    """JevK5 / Jev 官方格式的结构化问题集。"""

    return {
        "skill": {
            "type": "choice",
            "instructions": "用户最新问题属于哪个电商客服领域？",
            "criteria": SKILL_OPTIONS,
        },
        "anger": {
            "type": "score",
            "instructions": "买家的情绪焦急或愤怒程度如何？",
            "criteria": [
                "平静正常的业务咨询",
                "有些焦急或催促",
                "非常愤怒、投诉或强烈不满",
            ],
        },
        "handoff": {
            "type": "noul",
            "instructions": "买家明确要求转接人工客服，或遇到严重交易争议需人工介入",
            "criteria": {
                "true": "明确要求转人工，或存在严重交易争议需要人工介入",
                "false": "没有明确要求转人工，也不属于严重交易争议",
            },
        },
    }


def _unwrap_jev_body(body: dict[str, Any]) -> dict[str, Any]:
    """兼容阿里云网关可能的外层包装。"""

    if "choices" in body:
        return body
    for key in ("data", "showapi_res_body", "result"):
        nested = body.get(key)
        if isinstance(nested, dict) and "choices" in nested:
            return nested
    return body


async def predict_alicloud(
    client: httpx.AsyncClient,
    prompt: str,
    semaphore: asyncio.Semaphore,
    *,
    model: str,
    retries: int = 3,
    request_timeout: float = 30.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "state": prompt,
        "questions": _jev_questions(),
    }
    async with semaphore:
        for attempt in range(retries):
            try:
                response = await asyncio.wait_for(
                    client.post("/v1/systemone", json=payload),
                    timeout=request_timeout,
                )
                response.raise_for_status()
                body = response.json()
                # JevK5 返回 answers；官方 SDK 返回 choices；两种都兼容。
                answers = body.get("answers")
                if answers is None:
                    answers = _unwrap_jev_body(body).get("choices")
                if not isinstance(answers, dict) or "skill" not in answers:
                    return {
                        "prompt": prompt,
                        "jev_skill": None,
                        "jev_confidence": None,
                        "error": "unexpected response: "
                        + json.dumps(body, ensure_ascii=False)[:800],
                    }
                answer = answers["skill"]
                probabilities = answer.get("probabilities") or {}
                confidence = answer.get("confidence")
                if confidence is None:
                    confidence = max(probabilities.values(), default=0.5)
                return {
                    "prompt": prompt,
                    "jev_skill": normalize(answer.get("choice")),
                    "jev_confidence": float(confidence),
                    "usage": body.get("usage"),
                    "latency_ms": body.get("latency_ms"),
                }
            except Exception as exc:
                if attempt == retries - 1:
                    return {
                        "prompt": prompt,
                        "jev_skill": None,
                        "jev_confidence": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                await asyncio.sleep(2**attempt)
    return {"prompt": prompt, "jev_skill": None, "jev_confidence": None, "error": "unreachable"}


async def collect_alicloud(
    prompts: list[str],
    cache_path: Path,
    *,
    concurrency: int,
    request_timeout: float,
    model: str,
) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        cache = {row["prompt"]: row for row in load_jsonl(cache_path)}
        print(f"已加载 JevK5 缓存: {len(cache)} 条")

    missing = [prompt for prompt in prompts if cache.get(prompt, {}).get("jev_skill") is None]
    base_url = os.getenv("JEVK5_BASE_URL", "https://jev.market.alicloudapi.com")
    appcode = os.getenv("JEVK5_APPCODE", "")
    print(f"待调用 JevK5: {len(missing)} / {len(prompts)} 条，并发={concurrency}")
    print(f"base_url={base_url}, model={model}, request_timeout={request_timeout}s")
    if not appcode:
        raise RuntimeError("未设置 JEVK5_APPCODE。请先 export JEVK5_APPCODE=...")

    if missing:
        headers = {
            "Authorization": f"APPCODE {appcode}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=request_timeout,
            trust_env=False,
        ) as client:
            semaphore = asyncio.Semaphore(concurrency)
            tasks = [
                asyncio.create_task(
                    predict_alicloud(
                        client,
                        prompt,
                        semaphore,
                        model=model,
                        request_timeout=request_timeout,
                    )
                )
                for prompt in missing
            ]
            results = []
            for index, task in enumerate(asyncio.as_completed(tasks), start=1):
                result = await task
                results.append(result)
                if index % 20 == 0 or index == len(tasks):
                    errors = sum(1 for item in results if item.get("jev_skill") is None)
                    print(f"  JevK5 进度: {index}/{len(tasks)}，失败 {errors}")
        for result in results:
            cache[result["prompt"]] = result

    write_jsonl(cache_path, [cache[prompt] for prompt in prompts if prompt in cache])
    errors = sum(1 for prompt in prompts if cache.get(prompt, {}).get("jev_skill") is None)
    print(f"JevK5 调用完成，失败 {errors} 条，缓存写入: {cache_path}")
    return cache


async def collect_jev(
    prompts: list[str],
    cache_path: Path,
    *,
    concurrency: int,
    request_timeout: float = 30.0,
) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        cache = {row["prompt"]: row for row in load_jsonl(cache_path)}
        print(f"已加载 Jev 缓存: {len(cache)} 条")

    missing = [prompt for prompt in prompts if cache.get(prompt, {}).get("jev_skill") is None]
    base_url = os.getenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai")
    model = os.getenv("TYPESAFE_MODEL", "jev-latest")
    print(f"待调用 Jev: {len(missing)} / {len(prompts)} 条，并发={concurrency}")
    print(f"base_url={base_url}, model={model}, request_timeout={request_timeout}s")

    api_key = os.getenv("TYPESAFE_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "未设置 TYPESAFE_API_KEY。请先 export TYPESAFE_API_KEY=... 或 source /root/autodl-tmp/jev.env"
        )

    if missing:
        async with AsyncTypeSafeClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
        ) as client:
            semaphore = asyncio.Semaphore(concurrency)
            tasks = [
                asyncio.create_task(
                    predict_jev(
                        client,
                        prompt,
                        semaphore,
                        request_timeout=request_timeout,
                    )
                )
                for prompt in missing
            ]
            results = []
            for index, task in enumerate(asyncio.as_completed(tasks), start=1):
                result = await task
                results.append(result)
                if index % 20 == 0 or index == len(tasks):
                    errors = sum(1 for item in results if item.get("jev_skill") is None)
                    print(f"  Jev 进度: {index}/{len(tasks)}，失败 {errors}")
        for result in results:
            cache[result["prompt"]] = result

    write_jsonl(cache_path, [cache[prompt] for prompt in prompts if prompt in cache])
    errors = sum(1 for prompt in prompts if cache.get(prompt, {}).get("jev_skill") is None)
    print(f"Jev 调用完成，失败 {errors} 条，缓存写入: {cache_path}")
    return cache


def _accuracy(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if row[key]) / len(rows)


def analyze(
    gold_rows: list[dict[str, Any]],
    jev_cache: dict[str, dict[str, Any]],
    small_predictions: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    skipped = 0

    for gold_row in gold_rows:
        prompt = gold_row["prompt"]
        gold = gold_row["completion"]
        jev = jev_cache.get(prompt)
        small = small_predictions.get(prompt)
        if jev is None or jev.get("jev_skill") is None or small is None:
            skipped += 1
            continue

        jev_skill = normalize(jev["jev_skill"])
        jev_conf = float(jev.get("jev_confidence") or 0.0)
        small_skill = normalize(small["predicted"])
        small_conf = float(small.get("confidence") or 0.0)
        agree = jev_skill == small_skill

        details.append(
            {
                "prompt": prompt,
                "gold": gold,
                "jev_skill": jev_skill,
                "jev_confidence": jev_conf,
                "small_skill": small_skill,
                "small_confidence": small_conf,
                "agree": agree,
                "jev_correct": jev_skill == gold,
                "small_correct": small_skill == gold,
                "branch": "agreement" if agree else "disagreement",
            }
        )

    total = len(details)
    agreement = [row for row in details if row["agree"]]
    disagreement = [row for row in details if not row["agree"]]

    agreement_correct = sum(1 for row in agreement if row["jev_correct"])
    agreement_wrong = len(agreement) - agreement_correct
    disagreement_jev_correct = sum(1 for row in disagreement if row["jev_correct"])
    disagreement_small_correct = sum(1 for row in disagreement if row["small_correct"])
    disagreement_oracle_correct = sum(
        1 for row in disagreement if row["jev_correct"] or row["small_correct"]
    )

    def overall(disagreement_correct: int) -> float:
        return (agreement_correct + disagreement_correct) / total if total else 0.0

    threshold_results = []
    for threshold in THRESHOLDS:
        effective_agreement = [
            row
            for row in details
            if row["agree"]
            and min(row["jev_confidence"], row["small_confidence"]) >= threshold
        ]
        effective_agreement_prompts = {row["prompt"] for row in effective_agreement}
        effective_disagreement = [
            row for row in details if row["prompt"] not in effective_agreement_prompts
        ]
        ea_correct = sum(1 for row in effective_agreement if row["jev_correct"])
        ed_jev_correct = sum(1 for row in effective_disagreement if row["jev_correct"])
        ed_small_correct = sum(1 for row in effective_disagreement if row["small_correct"])
        ed_oracle_correct = sum(
            1 for row in effective_disagreement if row["jev_correct"] or row["small_correct"]
        )
        threshold_results.append(
            {
                "threshold": threshold,
                "effective_agreement_rate": round(len(effective_agreement) / total, 4) if total else 0.0,
                "effective_agreement_accuracy": round(ea_correct / len(effective_agreement), 4)
                if effective_agreement
                else None,
                "overall_if_disagreement_uses_jev": round((ea_correct + ed_jev_correct) / total, 4)
                if total
                else 0.0,
                "overall_if_disagreement_uses_small": round((ea_correct + ed_small_correct) / total, 4)
                if total
                else 0.0,
                "overall_if_disagreement_uses_oracle": round((ea_correct + ed_oracle_correct) / total, 4)
                if total
                else 0.0,
            }
        )

    summary = {
        "total": total,
        "skipped": skipped,
        "jev_alone_accuracy": round(_accuracy(details, "jev_correct"), 4),
        "small_alone_accuracy": round(_accuracy(details, "small_correct"), 4),
        "agreement": {
            "count": len(agreement),
            "rate": round(len(agreement) / total, 4) if total else 0.0,
            "accuracy": round(agreement_correct / len(agreement), 4) if agreement else None,
            "both_wrong_count": agreement_wrong,
            "both_wrong_rate": round(agreement_wrong / len(agreement), 4) if agreement else None,
        },
        "disagreement": {
            "count": len(disagreement),
            "rate": round(len(disagreement) / total, 4) if total else 0.0,
            "jev_accuracy": round(disagreement_jev_correct / len(disagreement), 4)
            if disagreement
            else None,
            "small_accuracy": round(disagreement_small_correct / len(disagreement), 4)
            if disagreement
            else None,
            "oracle_accuracy": round(disagreement_oracle_correct / len(disagreement), 4)
            if disagreement
            else None,
        },
        "simulated_overall": {
            "disagreement_uses_jev": round(overall(disagreement_jev_correct), 4),
            "disagreement_uses_small": round(overall(disagreement_small_correct), 4),
            "disagreement_uses_oracle": round(overall(disagreement_oracle_correct), 4),
        },
        "confidence_thresholds": threshold_results,
        "confusion_jev": {
            gold: dict(Counter(row["jev_skill"] for row in details if row["gold"] == gold))
            for gold in sorted({row["gold"] for row in details})
        },
        "confusion_small": {
            gold: dict(Counter(row["small_skill"] for row in details if row["gold"] == gold))
            for gold in sorted({row["gold"] for row in details})
        },
        "agreement_errors": [
            {
                "prompt": row["prompt"],
                "gold": row["gold"],
                "shared_skill": row["jev_skill"],
                "jev_confidence": row["jev_confidence"],
                "small_confidence": row["small_confidence"],
            }
            for row in agreement
            if not row["jev_correct"]
        ],
    }
    return summary, details


def print_summary(summary: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print("Jev / 小模型 / 裁决规则对比")
    print("=" * 72)
    print(f"有效样本           : {summary['total']}（跳过 {summary['skipped']}）")
    print(f"Jev 单独准确率     : {summary['jev_alone_accuracy']}")
    print(f"小模型单独准确率   : {summary['small_alone_accuracy']}")
    agreement = summary["agreement"]
    print(f"一致率             : {agreement['rate']}（{agreement['count']} 条）")
    print(f"一致分支准确率     : {agreement['accuracy']}")
    print(f"一致但错误(双错)   : {agreement['both_wrong_count']} 条 "
          f"({agreement['both_wrong_rate']})")
    disagreement = summary["disagreement"]
    print(f"不一致率           : {disagreement['rate']}（{disagreement['count']} 条）")
    print(f"  不一致时 Jev     : {disagreement['jev_accuracy']}")
    print(f"  不一致时 小模型  : {disagreement['small_accuracy']}")
    print(f"  不一致时 oracle  : {disagreement['oracle_accuracy']}")
    simulated = summary["simulated_overall"]
    print("模拟总准确率（一致用共同码，不一致交给）:")
    print(f"  Jev              : {simulated['disagreement_uses_jev']}")
    print(f"  小模型           : {simulated['disagreement_uses_small']}")
    print(f"  oracle           : {simulated['disagreement_uses_oracle']}")
    print("-" * 72)
    print("置信度阈值模拟（一致且双方置信度 >= 阈值才直接使用）:")
    for item in summary["confidence_thresholds"]:
        print(
            f"  threshold={item['threshold']:.1f}: "
            f"一致率={item['effective_agreement_rate']}, "
            f"一致准确率={item['effective_agreement_accuracy']}, "
            f"总准确率(Jev兜底)={item['overall_if_disagreement_uses_jev']}, "
            f"总准确率(oracle)={item['overall_if_disagreement_uses_oracle']}"
        )
    if summary["agreement_errors"]:
        print("-" * 72)
        print("一致但错误的样本（双错）:")
        for row in summary["agreement_errors"][:10]:
            print(f"  - gold={row['gold']}, shared={row['shared_skill']}, "
                  f"jev_conf={row['jev_confidence']:.3f}, small_conf={row['small_confidence']:.3f}")
            print(f"    {row['prompt']}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Jev 与小模型路由对比")
    parser.add_argument("--test-file", default="data/sft/test.jsonl")
    parser.add_argument(
        "--predictions-file",
        default="outputs/eval_sft_predictions.jsonl",
        help="evaluate.py 产出的逐样本预测文件",
    )
    parser.add_argument(
        "--provider",
        choices=("typesafe", "openrouter", "alicloud"),
        default="openrouter",
        help="Jev 接入方式：OpenRouter / TypeSafe / 阿里云 JevK5 网关",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="OpenRouter 模型 ID，默认 typesafe/jev-router",
    )
    parser.add_argument("--cache", default=None)
    parser.add_argument("--output", default="outputs/router_comparison.json")
    parser.add_argument("--details", default="outputs/router_comparison_details.jsonl")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--request-timeout", type=float, default=30.0)
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条，用于连通性测试")
    args = parser.parse_args()

    gold_rows = load_jsonl(args.test_file)
    if args.limit > 0:
        gold_rows = gold_rows[: args.limit]
    small_predictions = {row["prompt"]: row for row in load_jsonl(args.predictions_file)}
    print(f"测试集: {len(gold_rows)} 条；小模型预测: {len(small_predictions)} 条")

    if args.provider == "alicloud":
        model_name = args.model or os.getenv("JEVK5_MODEL", "JevK5-V0.3")
        cache_path = Path(args.cache or "outputs/jevk5_predictions.jsonl")
        jev_cache = asyncio.run(
            collect_alicloud(
                [row["prompt"] for row in gold_rows],
                cache_path,
                concurrency=args.concurrency,
                request_timeout=args.request_timeout,
                model=model_name,
            )
        )
    elif args.provider == "openrouter":
        model_name = args.model or os.getenv("OPENROUTER_MODEL", "typesafe/jev-router")
        cache_path = Path(args.cache or "outputs/openrouter_jev_predictions.jsonl")
        jev_cache = asyncio.run(
            collect_openrouter(
                [row["prompt"] for row in gold_rows],
                cache_path,
                concurrency=args.concurrency,
                request_timeout=args.request_timeout,
                model=model_name,
            )
        )
    else:
        model_name = args.model or os.getenv("TYPESAFE_MODEL", "jev-latest")
        cache_path = Path(args.cache or "outputs/jev_predictions.jsonl")
        jev_cache = asyncio.run(
            collect_jev(
                [row["prompt"] for row in gold_rows],
                cache_path,
                concurrency=args.concurrency,
                request_timeout=args.request_timeout,
            )
        )

    summary, details = analyze(gold_rows, jev_cache, small_predictions)
    summary["provider"] = args.provider
    summary["model"] = model_name
    summary["cache"] = str(cache_path)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_jsonl(args.details, details)
    print_summary(summary)
    print(f"汇总已写入: {output_path}")
    print(f"明细已写入: {args.details}")


if __name__ == "__main__":
    main()
