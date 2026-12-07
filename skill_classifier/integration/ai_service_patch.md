# 接入 ai_service 的改动清单

本文件描述如何把 `skill_arbiter.py` 接入现有 `ai_service`。**当前阶段只提供方案，不修改 ai_service 代码。**

## 0. 实测数据与设计修正（2026-11-14）

测试集：298 条独立 SFT test，JevK5（TypeSafe Jev 开源实现，Qwen 权重）与 Qwen3-0.6B LoRA 小模型各跑一遍。

| 指标 | 数值 |
|---|---:|
| JevK5 单独准确率 | 93.96% |
| 小模型单独准确率 | **98.32%** |
| 一致率 | 92.95%（277 条） |
| 一致分支准确率 | 99.64%（276/277） |
| 一致但错误（双错） | 1 条（0.36%） |
| 不一致率 | 7.05%（21 条） |
| 不一致时 JevK5 | 19.05%（4/21） |
| 不一致时 小模型 | **80.95%**（17/21） |
| oracle 上限（大模型在两者中选对） | 99.66% |

**结论：小模型是更强的单模型，但小模型的置信度不可靠；JevK5 的分歧信号能捕获 4/5 个小模型错误。默认保留原始设计“不一致 → 大模型”，高置信小模型覆盖 JevK5 只作为可选低成本模式。**

### 0.1 小模型错误归因（5 条）

| prompt | gold | 小模型 | 小模型置信度 | JevK5 | 关系 |
|---|---|---|---|---:|---|---|
| 再问一下，我的退款审核很慢 | after_sales | policy | 0.9966 | after_sales (0.9704) | 分歧 |
| 请问我的退款审核很慢 | after_sales | policy | 0.9996 | after_sales (0.9703) | 分歧 |
| 这个怎么用 | none | policy | 0.9654 | none (0.5238) | 分歧 |
| 你有什么功能 | none | policy | 0.9976 | none (0.8849) | 分歧 |
| 我昨天下的单怎么还没发货 | order | logistics | 0.8400 | logistics (0.8305) | 一致（双错） |

**4/5 个小模型错误是高置信（>0.96）且 JevK5 分歧；唯一双错置信度 0.84。**

- 置信度阈值只能筛出双错，筛不出另外 4 个高置信错误；
- JevK5 的分歧信号是比小模型置信度更好的错误检测器；
- 默认规则应是“不一致 → 大模型”，而不是“高置信小模型覆盖 JevK5”。

### 0.2 两种模式

| 模式 | 规则 | LLM 调用 | oracle 上限 |
|---|---|---:|---:|
| **默认（local_primary=False）** | 一致且 min conf >= 0.85 → 共同；否则 → LLM | 21 + 1 双错 ≈ 22（7.4%） | 99.66%（两候选）/ 100%（可选第三标签） |
| 低成本（local_primary=True） | 小模型 conf >= 0.9 → 小模型；否则按默认 | 2（0.67%） | 98.66% |

据此修正原设计中的四个不合理点：

1. **“一致就直接使用”缺少置信度门控**
   - 真实双错样本：`我昨天下的单怎么还没发货`，gold=`order_service`，两个模型都判 `logistics_service`，置信度 0.83/0.84。
   - 修正：两模型一致但任一方置信度低于 `0.85` 时，按不一致处理，交给大模型。
2. **不能用“小模型高置信”覆盖 JevK5 的分歧**
   - 4/5 个小模型错误都是高置信 + JevK5 分歧；如果让高置信小模型直接覆盖，会漏掉这 4 个可修复错误。
   - 修正：默认 `local_primary=False`，不一致交给大模型；`local_primary=True` 只作为成本敏感场景的可选模式。
3. **一致时硬限制工具范围有风险**
   - 修正：预加载技能的同时保留 `load_skill`，并在 SystemMessage 中明确“工具与用户问题不匹配时立即切换技能”。
4. **缺少分支指标**
   - 修正：记录 `strategy`、两边技能码、置信度、最终技能、最终答案是否正确；监控一致率、双错率、local_primary 比例、大模型裁决比例。

> 注意：JevK5 是开源实现（Qwen 权重），不是 TypeSafe 官方 Jev；报告中应写“JevK5（TypeSafe Jev 开源实现）”。
>
> 生产建议：小模型使用 **SFT 适配器**（98.32%），DPO 适配器（97.65%）保留为对照实验；DPO 改善了 order/logistics 边界，但 after_sales/policy/none 有回退。

## 1. 复制裁决模块

把 `skill_classifier/integration/skill_arbiter.py` 复制到：

```
ai_service/ai_project/agent/harness/validator/skill_arbiter.py
```

## 2. 新增配置

在 `ai_service/ai_project/common/settings.py` 的 `Settings` 中追加：

```python
skill_classifier_base_url: str = Field(
    "http://127.0.0.1:8003",
    description="技能码小模型推理服务地址",
)
skill_classifier_timeout_seconds: float = Field(
    2.0,
    description="调用小模型服务的超时秒数",
)
skill_classifier_internal_token: str = Field(
    "customer-internal-token",
    description="调用小模型服务的内部令牌",
)
skill_arbitration_confidence_threshold: float = Field(
    0.85,
    description="两模型一致时，任一方置信度低于该值就交给大模型；建议用 dev 集校准",
)
skill_arbitration_local_high_confidence: float = Field(
    0.9,
    description="小模型置信度高于该值时直接采用小模型，不让 JevK5 否决",
)
skill_arbitration_local_primary: bool = Field(
    False,
    description="是否启用小模型高置信覆盖；默认关闭，建议先 A/B 测试",
)
skill_arbitration_fallback_to_jev: bool = Field(
    True,
    description="小模型不可用时是否降级为仅使用 JevK5 结果",
)
```

## 3. 改造 Jev 前置检查

`agent/harness/validator/jev.py` 的 `check_input` 当前返回四元组。建议改为返回 dataclass，避免元组继续变长：

```python
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class JevInputCheck:
    need_handoff: bool
    skill_code: SkillCode | None
    confidence: float
    input_tokens: int
    output_tokens: int


async def check_input(messages: list[dict[str, Any]]) -> JevInputCheck:
    # ... 原有 Jev 调用不变 ...

    skill_answer = response.choices["skill"]
    skill = skill_answer.choice
    jev_confidence = skill_answer.confidence
    anger_score = response.scores["anger"].score
    anger_confidence = response.scores["anger"].confidence
    handoff = response.nouls["handoff"].noul

    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens

    if (
        handoff >= 0.8
        or anger_score >= 1.5
        or (anger_score >= 1.0 and anger_confidence < 0.4)
    ):
        return JevInputCheck(True, None, jev_confidence, input_tokens, output_tokens)

    skill_code = None if skill == "none" else SkillCode(skill)
    return JevInputCheck(False, skill_code, jev_confidence, input_tokens, output_tokens)
```

## 4. 改造 AgentExecutor

`agent/harness/run/executor.py` 中：

```python
from ai_project.agent.harness.validator.jev import check_input
from ai_project.agent.harness.validator.skill_arbiter import (
    SkillArbiter,
    SkillClassifierClient,
    build_arbitration_message,
    extract_current_text,
)
from ai_project.agent.harness.rules.skill import SkillCode


class AgentExecutor:
    def __init__(self, session: AsyncSession, agent: Any):
        self._settings = get_settings()
        self._session = session
        self._agent = agent
        self._validator = Validator(session)
        self._arbiter = SkillArbiter(
            SkillClassifierClient(
                base_url=self._settings.skill_classifier_base_url,
                internal_token=self._settings.skill_classifier_internal_token,
                timeout=self._settings.skill_classifier_timeout_seconds,
            ),
            confidence_threshold=self._settings.skill_arbitration_confidence_threshold,
            local_high_confidence=self._settings.skill_arbitration_local_high_confidence,
            local_primary=self._settings.skill_arbitration_local_primary,
            fallback_to_jev=self._settings.skill_arbitration_fallback_to_jev,
        )

    async def _execute_agent(self, runtime_context, payload):
        # 1. Jev 前置检查
        jev_check = await check_input(payload.messages)
        if jev_check.need_handoff:
            result = build_output(
                ReplyType.REQUEST_HANDOFF,
                text="已收到您的诉求，正在为您转接人工客服优先处理，请稍候。",
                handoff_summary="用户要求转接人工客服或情绪较为焦急，请人工客服优先介入处理。",
            )
            return result, jev_check.input_tokens, jev_check.output_tokens

        # 2. 小模型预测 + 一致性裁决
        arbitration = await self._arbiter.decide(
            extract_current_text(payload.messages),
            jev_check.skill_code.value if jev_check.skill_code else None,
            jev_confidence=jev_check.confidence,
        )
        skill_code = SkillCode(arbitration.skill_code) if arbitration.skill_code else None

        # 3. 构建消息：一致的技能规则会预加载；不一致时给大模型裁决说明
        messages = build_messages(
            payload,
            skill_code,
            arbitration_note=build_arbitration_message(arbitration),
        )

        call_back = UsageMetadataCallbackHandler()
        ...
        state = await self._agent.ainvoke(
            {"messages": messages, "active_skill_code": arbitration.skill_code},
            context=runtime_context,
            config={"callbacks": [call_back]},
        )
        ...
```

## 5. 改造 build_messages

`agent/harness/run/context.py`：

```python
def build_messages(
    payload: AgentRunRequest,
    skill_code: SkillCode | None = None,
    arbitration_note: str | None = None,
) -> list[BaseMessage]:
    # ... 原有逻辑 ...

    # 4. 技能规则
    if skill_code is not None:
        skill_definition = SKILL_CATALOG.get_definition(skill_code)
        skill_guidance = "\n".join(f"- {guidance}" for guidance in skill_definition.guidance)
        messages.append(
            SystemMessage(content=f"已经成功加载技能{skill_code}，请遵循以下规则:{skill_guidance}")
        )

    # 5. 裁决说明：无论一致还是不一致都注入，让大模型知道两个技能码
    if arbitration_note:
        messages.append(SystemMessage(content=arbitration_note))

    return messages
```

## 6. 行为说明

| 场景 | 默认模式（local_primary=False） | 可选低成本模式（local_primary=True） |
|---|---|---|
| 小模型置信度 >= 0.9 | 仍按不一致处理 → LLM | `local_primary`：直接采用小模型 |
| 两模型一致，且置信度都 >= 0.85 | `agreement`：采用共同技能码 | 同左 |
| 两模型一致，但任一方置信度 < 0.85 | `llm_decide`：双错风险 → LLM | 同左 |
| 两模型不一致 | `llm_decide`：两边技能码 + 置信度 → LLM | 若小模型 >= 0.9 则 `local_primary`；否则 → LLM |
| 两边都是 none | `agreement` | `agreement` |
| 小模型超时/不可用 | `fallback`：JevK5 兜底 | 同左 |

**关键点：**

- 默认模式保留你的原始设计：**不一致 → 大模型**。数据上 JevK5 的分歧能捕获 4/5 个小模型错误，不能因为小模型置信度高就跳过。
- `local_primary=True` 是成本优化模式：LLM 调用从约 22 条降到 2 条，但 298 条测试集上 oracle 从 99.66% 降到 98.66%。
- 即使预加载了技能，`load_skill` 始终可见，且 SystemMessage 明确要求“工具与用户问题不匹配时立即切换”。这解决了“一致时硬限制工具范围”的风险。

## 7. 启动顺序

1. 启动小模型服务：`skill_classifier`（端口 8003）。
2. 启动 ai_service（端口 8002）。
3. 确认 `skill_classifier_base_url` 指向小模型服务。
4. 用 `tests/test_arbiter.py` 和真实请求验证一致/不一致/降级三条路径。

## 8. 可观测性建议

在 `AgentTrace.result` 中追加裁决信息（不影响 customer_service 读取 `reply_type`）：

```python
run_result["_arbitration"] = {
    "strategy": arbitration.strategy,
    "jev_skill": arbitration.jev_skill,
    "jev_confidence": arbitration.jev_confidence,
    "local_skill": arbitration.local_skill,
    "local_confidence": arbitration.local_confidence,
    "agreed": arbitration.agreed,
    "final_skill": arbitration.skill_code,
    "reason": arbitration.reason,
}
```

生产监控至少统计：

- 一致率、不一致率
- **双错率**（一致但最终答错）
- `local_primary` 比例（小模型高置信直接采用）
- `llm_decide` 比例（真正调用大模型裁决的比例）
- 大模型裁决后的最终答案准确率
- 小模型超时/降级率

这些指标决定阈值（0.85 / 0.9）是否需要调，以及 JevK5 是否还值得保留。
