"""训练与推理共用的提示词。

数据文件里只保存 ``prompt`` 文本，系统提示词由训练/推理代码统一注入，
避免几千条数据重复同一段规则。
"""

from .labels import LABEL_DESCRIPTIONS, LABELS

SYSTEM_PROMPT = (
    "你是电商平台的客服技能码分类器。"
    "你的任务是根据用户当前消息（可能附带最近一轮上下文），从下列技能码中选择唯一一个最匹配的标签。\n\n"
    "可选技能码：\n"
    + "\n".join(f"- {label.value}: {LABEL_DESCRIPTIONS[label]}" for label in LABELS)
    + "\n\n"
    "判定规则：\n"
    "1. 只判断用户当前最需要处理的业务领域，不要回答用户问题。\n"
    "2. 用户查询某一笔具体订单、商品、售后单时，优先归入对应的业务技能，而不是 policy_service。\n"
    "3. 用户询问平台通用规则、政策或帮助说明时，归入 policy_service；一旦涉及自己的实际申请或进度，归入 after_sales_service。\n"
    "4. 用户问“快递到哪了”“物流进度”“运单号”“派送异常”归入 logistics_service；问“订单状态”“订单金额”“取消订单”“改地址”归入 order_service。\n"
    "5. 多条消息或多意图时，以最新一条消息的主要诉求为准；一条消息包含多个诉求时，以需要实际业务动作的那个为准。\n"
    "6. 日常寒暄、非电商话题、信息不足无法判断时，输出 none。\n\n"
    "输出要求：只输出一个技能码，不要输出解释、标点、JSON 或其他任何内容。"
)


def build_prompt(user_text: str, context: str | None = None) -> str:
    """拼接用户当前消息；有上下文时放在前面，保持训练/推理一致。"""

    user_text = user_text.strip()
    if not context:
        return user_text
    return f"对话上下文：\n{context.strip()}\n\n当前用户消息：\n{user_text}"


def build_messages(user_text: str, context: str | None = None) -> list[dict[str, str]]:
    """返回 chat 格式消息，供推理或人工检查使用。"""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(user_text, context)},
    ]
