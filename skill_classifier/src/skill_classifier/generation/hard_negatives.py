"""DPO 偏好对：正确标签 vs 易混淆标签。

每条数据只改变标签，不改变 prompt，让模型学习“同一句话为什么应该选 A 而不是 B”。
"""

from dataclasses import dataclass

from ..labels import SkillCode


@dataclass(frozen=True, slots=True)
class DPOPairSpec:
    prompt: str
    chosen: SkillCode
    rejected: SkillCode
    intent: str
    difficulty: str = "hard"


def _pair(prompt: str, chosen: SkillCode, rejected: SkillCode, intent: str, difficulty: str = "hard"):
    return DPOPairSpec(prompt=prompt, chosen=chosen, rejected=rejected, intent=intent, difficulty=difficulty)


DPO_PAIRS: tuple[DPOPairSpec, ...] = (
    # 1. order_service vs logistics_service：问订单进度/发货，不是物流轨迹
    _pair("我的订单现在是什么状态", SkillCode.ORDER_SERVICE, SkillCode.LOGISTICS_SERVICE, "order_vs_logistics"),
    _pair("订单 ORDER_001 什么时候能发货", SkillCode.ORDER_SERVICE, SkillCode.LOGISTICS_SERVICE, "order_vs_logistics"),
    _pair("我昨天下的单怎么还没发货", SkillCode.ORDER_SERVICE, SkillCode.LOGISTICS_SERVICE, "order_vs_logistics"),
    _pair("帮我看看订单 ORDER_002 的进度", SkillCode.ORDER_SERVICE, SkillCode.LOGISTICS_SERVICE, "order_vs_logistics"),
    _pair("订单 ORDER_003 显示待发货，正常吗", SkillCode.ORDER_SERVICE, SkillCode.LOGISTICS_SERVICE, "order_vs_logistics"),
    _pair("我的订单为什么还没处理", SkillCode.ORDER_SERVICE, SkillCode.LOGISTICS_SERVICE, "order_vs_logistics"),

    # 2. logistics_service vs order_service：问快递/运单/配送，不是订单详情
    _pair("我的快递现在到哪了", SkillCode.LOGISTICS_SERVICE, SkillCode.ORDER_SERVICE, "logistics_vs_order"),
    _pair("订单 ORDER_004 的物流信息", SkillCode.LOGISTICS_SERVICE, SkillCode.ORDER_SERVICE, "logistics_vs_order"),
    _pair("帮我查一下运单号", SkillCode.LOGISTICS_SERVICE, SkillCode.ORDER_SERVICE, "logistics_vs_order"),
    _pair("我的包裹卡在中转站了", SkillCode.LOGISTICS_SERVICE, SkillCode.ORDER_SERVICE, "logistics_vs_order"),
    _pair("快递显示派送中，今天能到吗", SkillCode.LOGISTICS_SERVICE, SkillCode.ORDER_SERVICE, "logistics_vs_order"),
    _pair("订单 ORDER_005 的配送进度", SkillCode.LOGISTICS_SERVICE, SkillCode.ORDER_SERVICE, "logistics_vs_order"),

    # 3. after_sales_service vs policy_service：用户自己的实际申请，不是通用规则
    _pair("我申请退款三天了，怎么还没到账", SkillCode.AFTER_SALES_SERVICE, SkillCode.POLICY_SERVICE, "after_sales_vs_policy"),
    _pair("我的退货进度到哪了", SkillCode.AFTER_SALES_SERVICE, SkillCode.POLICY_SERVICE, "after_sales_vs_policy"),
    _pair("订单 ORDER_006 的售后申请通过了吗", SkillCode.AFTER_SALES_SERVICE, SkillCode.POLICY_SERVICE, "after_sales_vs_policy"),
    _pair("退款为什么被拒绝了", SkillCode.AFTER_SALES_SERVICE, SkillCode.POLICY_SERVICE, "after_sales_vs_policy"),
    _pair("退货已经寄出，什么时候退款", SkillCode.AFTER_SALES_SERVICE, SkillCode.POLICY_SERVICE, "after_sales_vs_policy"),
    _pair("售后单 AS_001 现在是什么状态", SkillCode.AFTER_SALES_SERVICE, SkillCode.POLICY_SERVICE, "after_sales_vs_policy"),

    # 4. policy_service vs after_sales_service：通用规则，不涉及具体申请
    _pair("七天无理由退货的规则是什么", SkillCode.POLICY_SERVICE, SkillCode.AFTER_SALES_SERVICE, "policy_vs_after_sales"),
    _pair("退款一般多久到账", SkillCode.POLICY_SERVICE, SkillCode.AFTER_SALES_SERVICE, "policy_vs_after_sales"),
    _pair("什么情况下不能退货", SkillCode.POLICY_SERVICE, SkillCode.AFTER_SALES_SERVICE, "policy_vs_after_sales"),
    _pair("退货运费谁承担", SkillCode.POLICY_SERVICE, SkillCode.AFTER_SALES_SERVICE, "policy_vs_after_sales"),
    _pair("售后申请的有效期是多久", SkillCode.POLICY_SERVICE, SkillCode.AFTER_SALES_SERVICE, "policy_vs_after_sales"),
    _pair("商品保修期是多久", SkillCode.POLICY_SERVICE, SkillCode.AFTER_SALES_SERVICE, "policy_vs_after_sales"),

    # 5. order_service vs after_sales_service：取消/改地址是订单操作，不是售后
    _pair("我要取消订单 ORDER_007", SkillCode.ORDER_SERVICE, SkillCode.AFTER_SALES_SERVICE, "order_vs_after_sales"),
    _pair("订单 ORDER_008 能改收货地址吗", SkillCode.ORDER_SERVICE, SkillCode.AFTER_SALES_SERVICE, "order_vs_after_sales"),
    _pair("我想把订单 ORDER_009 的地址改一下", SkillCode.ORDER_SERVICE, SkillCode.AFTER_SALES_SERVICE, "order_vs_after_sales"),
    _pair("我的订单可以取消吗", SkillCode.ORDER_SERVICE, SkillCode.AFTER_SALES_SERVICE, "order_vs_after_sales"),
    _pair("帮我确认一下订单 ORDER_010 的收件地址", SkillCode.ORDER_SERVICE, SkillCode.AFTER_SALES_SERVICE, "order_vs_after_sales"),
    _pair("订单 ORDER_011 买了哪些东西", SkillCode.ORDER_SERVICE, SkillCode.AFTER_SALES_SERVICE, "order_vs_after_sales"),

    # 6. after_sales_service vs order_service：售后申请/进度，不是订单详情
    _pair("我要申请换货", SkillCode.AFTER_SALES_SERVICE, SkillCode.ORDER_SERVICE, "after_sales_vs_order"),
    _pair("帮我查一下我的售后记录", SkillCode.AFTER_SALES_SERVICE, SkillCode.ORDER_SERVICE, "after_sales_vs_order"),
    _pair("换货的商品什么时候寄出", SkillCode.AFTER_SALES_SERVICE, SkillCode.ORDER_SERVICE, "after_sales_vs_order"),
    _pair("我的退款金额不对", SkillCode.AFTER_SALES_SERVICE, SkillCode.ORDER_SERVICE, "after_sales_vs_order"),
    _pair("订单 ORDER_012 的退款申请需要补充什么", SkillCode.AFTER_SALES_SERVICE, SkillCode.ORDER_SERVICE, "after_sales_vs_order"),
    _pair("我收到的商品少了一件，怎么申请补发", SkillCode.AFTER_SALES_SERVICE, SkillCode.ORDER_SERVICE, "after_sales_vs_order"),

    # 7. product_service vs none：明确的商品咨询，不应被判成寒暄/无关
    _pair("有没有适合跑步的耳机推荐", SkillCode.PRODUCT_SERVICE, SkillCode.NONE, "product_vs_none"),
    _pair("这个手机壳支持无线充电吗", SkillCode.PRODUCT_SERVICE, SkillCode.NONE, "product_vs_none"),
    _pair("帮我找一款200元以内的机械键盘", SkillCode.PRODUCT_SERVICE, SkillCode.NONE, "product_vs_none"),
    _pair("这台笔记本的屏幕有多大", SkillCode.PRODUCT_SERVICE, SkillCode.NONE, "product_vs_none"),
    _pair("这款面膜敏感肌能用吗", SkillCode.PRODUCT_SERVICE, SkillCode.NONE, "product_vs_none"),
    _pair("这个电饭煲是几升的", SkillCode.PRODUCT_SERVICE, SkillCode.NONE, "product_vs_none"),

    # 8. none vs product_service：寒暄/无关话题，不应被强行归入商品
    _pair("你好", SkillCode.NONE, SkillCode.PRODUCT_SERVICE, "none_vs_product", "easy"),
    _pair("在吗", SkillCode.NONE, SkillCode.PRODUCT_SERVICE, "none_vs_product", "easy"),
    _pair("谢谢", SkillCode.NONE, SkillCode.PRODUCT_SERVICE, "none_vs_product", "easy"),
    _pair("我随便看看", SkillCode.NONE, SkillCode.PRODUCT_SERVICE, "none_vs_product", "easy"),
    _pair("今天天气怎么样", SkillCode.NONE, SkillCode.PRODUCT_SERVICE, "none_vs_product", "easy"),
    _pair("你能推荐一部电影吗", SkillCode.NONE, SkillCode.PRODUCT_SERVICE, "none_vs_product", "easy"),

    # 9. logistics_service vs after_sales_service：配送异常是物流，不是售后
    _pair("我的包裹显示已签收但我没收到", SkillCode.LOGISTICS_SERVICE, SkillCode.AFTER_SALES_SERVICE, "logistics_vs_after_sales"),
    _pair("我的快递为什么被退回了", SkillCode.LOGISTICS_SERVICE, SkillCode.AFTER_SALES_SERVICE, "logistics_vs_after_sales"),
    _pair("快递显示异常，是怎么回事", SkillCode.LOGISTICS_SERVICE, SkillCode.AFTER_SALES_SERVICE, "logistics_vs_after_sales"),
    _pair("我的包裹被放在驿站了，怎么取", SkillCode.LOGISTICS_SERVICE, SkillCode.AFTER_SALES_SERVICE, "logistics_vs_after_sales"),
    _pair("订单 ORDER_013 的快递为什么停了两天", SkillCode.LOGISTICS_SERVICE, SkillCode.AFTER_SALES_SERVICE, "logistics_vs_after_sales"),
    _pair("这个快递需要本人签收吗", SkillCode.LOGISTICS_SERVICE, SkillCode.AFTER_SALES_SERVICE, "logistics_vs_after_sales"),

    # 10. policy_service vs order_service：通用规则，不是某一笔订单
    _pair("优惠券的使用规则是什么", SkillCode.POLICY_SERVICE, SkillCode.ORDER_SERVICE, "policy_vs_order"),
    _pair("运费怎么计算", SkillCode.POLICY_SERVICE, SkillCode.ORDER_SERVICE, "policy_vs_order"),
    _pair("会员有什么权益", SkillCode.POLICY_SERVICE, SkillCode.ORDER_SERVICE, "policy_vs_order"),
    _pair("发票怎么开", SkillCode.POLICY_SERVICE, SkillCode.ORDER_SERVICE, "policy_vs_order"),
    _pair("价格保护规则是什么", SkillCode.POLICY_SERVICE, SkillCode.ORDER_SERVICE, "policy_vs_order"),
    _pair("平台支持哪些支付方式", SkillCode.POLICY_SERVICE, SkillCode.ORDER_SERVICE, "policy_vs_order"),
)
