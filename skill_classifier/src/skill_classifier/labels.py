"""技能码标签定义与归一化。"""

from enum import StrEnum


class SkillCode(StrEnum):
    """客服技能码，与 ai_service 中的 SkillCode 保持一致。"""

    PRODUCT_SERVICE = "product_service"
    ORDER_SERVICE = "order_service"
    LOGISTICS_SERVICE = "logistics_service"
    AFTER_SALES_SERVICE = "after_sales_service"
    POLICY_SERVICE = "policy_service"
    NONE = "none"


LABELS: tuple[SkillCode, ...] = tuple(SkillCode)

# 标签的中文说明，同时用于系统提示词和人工审阅。
LABEL_DESCRIPTIONS: dict[SkillCode, str] = {
    SkillCode.PRODUCT_SERVICE: "商品搜索、商品详情、规格、价格、实时库存",
    SkillCode.ORDER_SERVICE: "订单列表、订单详情、订单状态、金额、取消订单、修改收货地址",
    SkillCode.LOGISTICS_SERVICE: "发货进度、快递公司、运单号、物流轨迹、配送异常",
    SkillCode.AFTER_SALES_SERVICE: "用户实际发起的退款、退货、换货申请及其处理进度",
    SkillCode.POLICY_SERVICE: "平台通用规则、售后政策、帮助说明，不针对某一笔具体业务",
    SkillCode.NONE: "日常寒暄、非电商话题、信息不足无法归类",
}

# 模型/上游可能传来的别名，统一映射到规范标签。
LABEL_ALIASES: dict[str, SkillCode] = {
    "product": SkillCode.PRODUCT_SERVICE,
    "product_service": SkillCode.PRODUCT_SERVICE,
    "商品": SkillCode.PRODUCT_SERVICE,
    "商品服务": SkillCode.PRODUCT_SERVICE,
    "order": SkillCode.ORDER_SERVICE,
    "order_service": SkillCode.ORDER_SERVICE,
    "订单": SkillCode.ORDER_SERVICE,
    "订单服务": SkillCode.ORDER_SERVICE,
    "logistics": SkillCode.LOGISTICS_SERVICE,
    "logistics_service": SkillCode.LOGISTICS_SERVICE,
    "物流": SkillCode.LOGISTICS_SERVICE,
    "物流服务": SkillCode.LOGISTICS_SERVICE,
    "after_sales": SkillCode.AFTER_SALES_SERVICE,
    "after_sales_service": SkillCode.AFTER_SALES_SERVICE,
    "售后": SkillCode.AFTER_SALES_SERVICE,
    "售后服务": SkillCode.AFTER_SALES_SERVICE,
    "policy": SkillCode.POLICY_SERVICE,
    "policy_service": SkillCode.POLICY_SERVICE,
    "政策": SkillCode.POLICY_SERVICE,
    "规则": SkillCode.POLICY_SERVICE,
    "none": SkillCode.NONE,
    "other": SkillCode.NONE,
    "无": SkillCode.NONE,
}


def normalize_label(value: str) -> str:
    """把上游标签归一化为规范的技能码字符串；无法识别时返回 ``none``。"""

    key = value.strip().lower()
    label = LABEL_ALIASES.get(key)
    return label.value if label is not None else SkillCode.NONE.value


def is_valid_label(value: str) -> bool:
    return value in LABELS
