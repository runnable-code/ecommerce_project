"""人工编写的种子问法。

每个标签 17 条常规问法 + 3 条依赖上下文的问法，共 20 条，
正好构成当前样本集（每类 20 条）。扩量时由 ``templates.py`` 在种子基础上做槽位扩展。
"""

from dataclasses import dataclass

from ..labels import SkillCode


@dataclass(frozen=True, slots=True)
class Seed:
    text: str
    intent: str
    difficulty: str = "easy"  # easy | medium | hard
    group: str = "seed"


SEEDS: dict[SkillCode, list[Seed]] = {
    SkillCode.PRODUCT_SERVICE: [
        Seed("有没有适合跑步的耳机推荐", "product_recommend"),
        Seed("这个手机壳支持无线充电吗", "product_feature"),
        Seed("帮我找一款200元以内的机械键盘", "product_search"),
        Seed("这台笔记本的屏幕有多大", "product_spec"),
        Seed("保温杯有白色的吗", "product_variant"),
        Seed("你们家空气炸锅是什么容量", "product_spec"),
        Seed("我想买一双42码的篮球鞋", "product_variant"),
        Seed("这款洗衣机的噪音大不大", "product_feature"),
        Seed("儿童书包适合几年级的孩子", "product_recommend"),
        Seed("这个相机的像素是多少", "product_spec"),
        Seed("这款面膜敏感肌能用吗", "product_feature", "medium"),
        Seed("有没有买二送一的零食", "product_promotion", "medium"),
        Seed("帮我搜一下降噪耳机", "product_search"),
        Seed("这个台灯能调亮度吗", "product_feature"),
        Seed("这件羽绒服有XL码吗", "product_variant"),
        Seed("扫地机器人能清理地毯吗", "product_feature"),
        Seed("这个电饭煲是几升的", "product_spec"),
    ],
    SkillCode.ORDER_SERVICE: [
        Seed("我的订单现在是什么状态", "order_status"),
        Seed("帮我查一下我最近买的那个订单", "order_detail"),
        Seed("我要取消订单 ORDER_001", "order_cancel"),
        Seed("订单 ORDER_002 能改收货地址吗", "order_address"),
        Seed("我昨天下的单怎么还没发货", "order_shipment", "medium"),
        Seed("这个订单一共多少钱", "order_amount"),
        Seed("帮我看看我的订单列表", "order_list"),
        Seed("订单 ORDER_003 买了哪些东西", "order_items"),
        Seed("我想把订单 ORDER_004 的地址改一下", "order_address"),
        Seed("我的订单为什么被取消了", "order_status", "medium"),
        Seed("订单 ORDER_005 的金额是多少", "order_amount"),
        Seed("我下了两单，哪一单还没付款", "order_status", "medium"),
        Seed("订单 ORDER_006 什么时候能发货", "order_shipment", "medium"),
        Seed("帮我找一下上周买的订单", "order_list"),
        Seed("我的订单显示已支付，是真的吗", "order_status", "medium"),
        Seed("我想取消刚才那个订单", "order_cancel"),
        Seed("订单 ORDER_008 的收货人是谁", "order_detail"),
    ],
    SkillCode.LOGISTICS_SERVICE: [
        Seed("我的快递现在到哪了", "logistics_tracking"),
        Seed("订单 ORDER_001 的物流信息", "logistics_tracking"),
        Seed("帮我查一下运单号", "logistics_tracking"),
        Seed("快递怎么一直不动", "logistics_exception", "medium"),
        Seed("我的包裹显示已签收但我没收到", "logistics_exception", "hard"),
        Seed("这个订单发的是哪家快递", "logistics_carrier"),
        Seed("物流几天能到", "logistics_eta", "medium"),
        Seed("订单 ORDER_002 什么时候能送到", "logistics_eta", "medium"),
        Seed("我的快递为什么被退回了", "logistics_exception", "medium"),
        Seed("能帮我改一下配送时间吗", "logistics_delivery", "medium"),
        Seed("物流显示运输中是什么意思", "logistics_status"),
        Seed("订单 ORDER_003 的快递单号是多少", "logistics_tracking"),
        Seed("我的包裹卡在中转站了", "logistics_exception", "medium"),
        Seed("快递员电话是多少", "logistics_carrier"),
        Seed("怎么查看物流轨迹", "logistics_tracking"),
        Seed("订单 ORDER_004 从哪个仓库发货", "logistics_carrier", "medium"),
        Seed("我的快递显示派送中，今天能到吗", "logistics_eta", "medium"),
    ],
    SkillCode.AFTER_SALES_SERVICE: [
        Seed("我申请退款三天了，怎么还没到账", "after_sales_refund", "medium"),
        Seed("我的退货进度到哪了", "after_sales_progress"),
        Seed("订单 ORDER_001 的售后申请通过了吗", "after_sales_progress"),
        Seed("我要申请换货", "after_sales_apply"),
        Seed("退款为什么被拒绝了", "after_sales_reject", "medium"),
        Seed("帮我查一下我的售后记录", "after_sales_list"),
        Seed("退货已经寄出，什么时候退款", "after_sales_refund", "medium"),
        Seed("订单 ORDER_002 的退款处理得怎么样了", "after_sales_progress"),
        Seed("我申请了退货，怎么还没人审核", "after_sales_progress", "medium"),
        Seed("换货的商品什么时候寄出", "after_sales_progress", "medium"),
        Seed("我的退款金额不对", "after_sales_amount", "medium"),
        Seed("售后单 AS_001 现在是什么状态", "after_sales_progress"),
        Seed("我想撤销退货申请", "after_sales_cancel", "medium"),
        Seed("我的退款什么时候到账", "after_sales_refund", "medium"),
        Seed("我的售后申请一直显示处理中", "after_sales_progress", "medium"),
        Seed("订单 ORDER_003 的换货进度", "after_sales_progress"),
        Seed("退货物流已经签收，为什么还没退款", "after_sales_refund", "medium"),
    ],
    SkillCode.POLICY_SERVICE: [
        Seed("七天无理由退货的规则是什么", "policy_return"),
        Seed("退款一般多久到账", "policy_refund"),
        Seed("你们支持哪些售后政策", "policy_after_sales"),
        Seed("什么情况下不能退货", "policy_return"),
        Seed("运费险怎么用", "policy_shipping_insurance"),
        Seed("换货需要自己承担运费吗", "policy_freight"),
        Seed("会员有什么权益", "policy_member"),
        Seed("优惠券的使用规则是什么", "policy_coupon"),
        Seed("商品保修期是多久", "policy_warranty"),
        Seed("发票怎么开", "policy_invoice"),
        Seed("支持货到付款吗", "policy_payment"),
        Seed("退货对商品完好有什么要求", "policy_return"),
        Seed("平台怎么处理假货", "policy_fake"),
        Seed("运费怎么计算", "policy_freight"),
        Seed("售后申请的有效期是多久", "policy_after_sales"),
        Seed("积分怎么获得", "policy_points"),
        Seed("价格保护规则是什么", "policy_price_protection"),
    ],
    SkillCode.NONE: [
        Seed("你好", "greeting", "easy", "none"),
        Seed("在吗", "greeting", "easy", "none"),
        Seed("谢谢", "thanks", "easy", "none"),
        Seed("你是谁", "identity", "easy", "none"),
        Seed("今天天气怎么样", "off_topic", "easy", "none"),
        Seed("给我讲个笑话", "off_topic", "easy", "none"),
        Seed("你们公司在哪里", "off_topic", "easy", "none"),
        Seed("我要投诉你们", "complaint", "medium", "none"),
        Seed("拜拜", "farewell", "easy", "none"),
        Seed("你能帮我写一首诗吗", "off_topic", "easy", "none"),
        Seed("你们老板是谁", "off_topic", "easy", "none"),
        Seed("我心情不好", "off_topic", "easy", "none"),
        Seed("1+1等于几", "off_topic", "easy", "none"),
        Seed("帮我订一张机票", "off_topic", "easy", "none"),
        Seed("你能说英语吗", "off_topic", "easy", "none"),
        Seed("这个怎么用", "ambiguous", "hard", "none"),
        Seed("好的", "acknowledgement", "easy", "none"),
    ],
}

# 依赖最近一轮上下文的样本，用于训练指代/省略场景。
CONTEXT_SEEDS: dict[SkillCode, list[Seed]] = {
    SkillCode.PRODUCT_SERVICE: [
        Seed("上一轮客服：您想了解哪款商品的详情？\n用户：刚才那款蓝牙耳机", "product_detail_context", "medium"),
        Seed("上一轮客服：您是要查询商品库存还是平台规则？\n用户：商品库存", "product_stock_context", "medium"),
        Seed("上一轮客服：请问您要找什么类型的产品？\n用户：适合送女朋友的", "product_recommend_context", "medium"),
    ],
    SkillCode.ORDER_SERVICE: [
        Seed("上一轮客服：请问您要取消哪个订单？\n用户：ORDER_001", "order_cancel_context", "medium"),
        Seed("上一轮客服：您是要查订单状态还是物流进度？\n用户：订单状态", "order_status_context", "medium"),
        Seed("上一轮客服：请问您要查询哪一笔订单？\n用户：昨天买的那笔", "order_detail_context", "medium"),
    ],
    SkillCode.LOGISTICS_SERVICE: [
        Seed("上一轮客服：您是要查订单状态还是物流进度？\n用户：物流进度", "logistics_context", "medium"),
        Seed("上一轮客服：请问您要查询哪个订单的物流？\n用户：昨天买的那单", "logistics_context", "medium"),
        Seed("上一轮客服：您是要查物流还是售后？\n用户：物流", "logistics_context", "medium"),
    ],
    SkillCode.AFTER_SALES_SERVICE: [
        Seed("上一轮客服：您是要咨询退款规则还是查询退款进度？\n用户：我的退款进度", "after_sales_context", "medium"),
        Seed("上一轮客服：您是想换货还是退货？\n用户：换货", "after_sales_context", "medium"),
        Seed("上一轮客服：您是要查物流还是售后？\n用户：售后", "after_sales_context", "medium"),
    ],
    SkillCode.POLICY_SERVICE: [
        Seed("上一轮客服：您是要查询商品详情还是平台规则？\n用户：平台规则", "policy_context", "medium"),
        Seed("上一轮客服：您想了解退货政策还是申请退货？\n用户：退货政策", "policy_context", "medium"),
        Seed("上一轮客服：请问您要咨询哪方面的规则？\n用户：优惠券", "policy_context", "medium"),
    ],
    SkillCode.NONE: [
        Seed("上一轮客服：您好，请问有什么可以帮您？\n用户：你好", "greeting_context", "easy", "none"),
        Seed("上一轮客服：请问您还需要其他帮助吗？\n用户：不用了，谢谢", "farewell_context", "easy", "none"),
        Seed("上一轮客服：您是在咨询电商业务吗？\n用户：不是，我就随便聊聊", "off_topic_context", "easy", "none"),
    ],
}
