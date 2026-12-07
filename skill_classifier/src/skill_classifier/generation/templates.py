"""扩量用的槽位模板。

样本集直接使用 ``seeds.py`` 的人工种子；审批通过后，``build_sft.py --mode full``
会用这些模板生成更大规模的数据。模板只做确定性扩展，不依赖外部 LLM。
"""

from dataclasses import dataclass
from itertools import product

from ..labels import SkillCode

SLOTS: dict[str, tuple[str, ...]] = {
    "product": (
        "耳机", "手机壳", "机械键盘", "笔记本", "保温杯", "空气炸锅", "篮球鞋",
        "儿童书包", "相机", "面膜", "零食", "台灯", "羽绒服", "扫地机器人",
        "电饭煲", "智能手表", "行李箱", "洗面奶", "显示器", "蓝牙音箱",
    ),
    "price": ("50", "100", "200", "300", "500", "800", "1000", "1500", "2000"),
    "feature": ("无线充电", "降噪", "防水", "定时", "调亮度", "折叠", "蓝牙连接", "快充"),
    "color": ("白色", "黑色", "蓝色", "粉色", "灰色", "红色"),
    "spec": ("容量", "尺寸", "重量", "像素", "续航", "功率", "刷新率"),
    "scene": ("跑步", "通勤", "办公", "旅行", "学生", "送女朋友", "送父母", "户外"),
    "size": ("S", "M", "L", "XL", "XXL", "38", "40", "42", "44"),
    "feature_phrase": (
        "手机壳支持无线充电", "智能手表支持无线充电", "耳机支持无线充电",
        "耳机支持降噪", "蓝牙音箱支持降噪", "智能手表支持防水",
        "相机支持防水", "蓝牙音箱支持防水", "保温杯支持防水",
        "空气炸锅支持定时", "电饭煲支持定时", "台灯支持调亮度",
        "显示器支持调亮度", "行李箱支持折叠", "台灯支持折叠",
        "耳机支持蓝牙连接", "蓝牙音箱支持蓝牙连接", "智能手表支持蓝牙连接",
        "手机壳支持快充", "智能手表支持快充", "耳机支持快充",
    ),
    "color_product": (
        "耳机", "手机壳", "机械键盘", "笔记本", "保温杯", "篮球鞋",
        "儿童书包", "相机", "台灯", "羽绒服", "行李箱", "蓝牙音箱",
    ),
    "spec_phrase": (
        "保温杯的容量", "空气炸锅的容量", "电饭煲的容量",
        "笔记本的尺寸", "显示器的尺寸", "行李箱的尺寸",
        "笔记本的重量", "相机的重量", "扫地机器人的重量",
        "相机的像素", "耳机的续航", "智能手表的续航", "蓝牙音箱的续航",
        "空气炸锅的功率", "电饭煲的功率", "台灯的功率",
        "显示器的刷新率", "笔记本的刷新率",
    ),
    "shoe_size": ("38", "40", "42", "44"),
    "clothes_size": ("S", "M", "L", "XL", "XXL"),
    "scene_suitable": (
        "耳机适合跑步", "篮球鞋适合跑步", "耳机适合通勤", "行李箱适合通勤",
        "笔记本适合办公", "显示器适合办公", "行李箱适合旅行", "蓝牙音箱适合旅行",
        "儿童书包适合学生", "耳机适合送女朋友", "保温杯适合送父母", "蓝牙音箱适合户外",
    ),
    "scene_recommend": (
        "适合跑步的耳机", "适合跑步的篮球鞋", "适合通勤的耳机", "适合通勤的行李箱",
        "适合办公的笔记本", "适合办公的显示器", "适合旅行的行李箱", "适合旅行的蓝牙音箱",
        "适合学生的儿童书包", "适合送女朋友的耳机", "适合送父母的保温杯", "适合户外的蓝牙音箱",
    ),
    "order_id": tuple(f"ORDER_{index:03d}" for index in range(1, 61)),
    "as_id": tuple(f"AS_{index:03d}" for index in range(1, 31)),
    "time": ("昨天", "今天上午", "前天", "上周", "前几天", "上个月", "刚才"),
    "logistics_status": ("运输中", "派送中", "已签收", "待揽收", "中转", "异常"),
    "logistics_issue": ("卡在中转站", "被退回", "迟迟不动", "显示签收但我没收到", "停在同一个城市"),
    "duration": ("多久", "几天", "几个工作日", "24小时"),
    "policy_topic": (
        "七天无理由退货", "运费险", "优惠券", "会员权益", "商品保修",
        "发票", "货到付款", "价格保护", "积分", "退货运费",
    ),
    "after_sales_issue": ("金额不对", "被拒绝", "一直处理中", "还没到账", "审核很慢"),
    "policy_question": (
        "七天无理由退货的规则是什么",
        "退款一般多久到账",
        "你们支持哪些售后政策",
        "什么情况下不能退货",
        "运费险怎么用",
        "换货需要自己承担运费吗",
        "会员有什么权益",
        "优惠券的使用规则是什么",
        "商品保修期是多久",
        "发票怎么开",
        "支持货到付款吗",
        "退货对商品完好有什么要求",
        "平台怎么处理假货",
        "运费怎么计算",
        "售后申请的有效期是多久",
        "积分怎么获得",
        "价格保护规则是什么",
        "预售商品可以退吗",
        "客服的工作时间是什么时候",
        "未成年人可以下单吗",
        "平台支持哪些支付方式",
        "会员可以免运费吗",
        "退货运费谁承担",
        "商品降价了可以补差价吗",
        "开箱验货有什么规定",
        "签收时需要注意什么",
        "修改收货地址的规则是什么",
        "取消订单有什么限制",
        "发票可以开哪些类型",
        "企业采购怎么开票",
        "会员等级怎么升级",
        "积分会过期吗",
        "优惠券可以叠加使用吗",
        "退款后优惠券会退回吗",
        "运费险理赔流程是什么",
        "换货需要多长时间",
        "维修保修范围包括哪些",
        "支持上门取件吗",
        "退款可以退到哪些账户",
        "退款审核需要多久",
        "配送范围包括哪些地区",
        "支持分期付款吗",
        "限购规则是什么",
        "实名认证怎么操作",
        "账号安全有什么建议",
        "隐私政策在哪里查看",
        "怎么投诉商家",
        "商家入驻需要什么条件",
        "评价规则是什么",
        "保价服务怎么申请",
    ),
    "none_question": (
        "今天天气怎么样", "明天会下雨吗", "现在几点了", "今天几号", "北京今天冷吗",
        "上海天气如何", "1+1等于几", "100乘以3是多少", "圆的面积怎么算", "9的平方根是多少",
        "最近有什么好看的剧", "你喜欢什么音乐", "晚上吃什么好", "附近有什么好吃的", "周末去哪里玩",
        "怎么学做红烧肉", "你能说英语吗", "苹果用英语怎么说", "Python怎么做排序", "什么是递归",
        "地球为什么是圆的", "太阳离我们有多远", "什么是黑洞", "恐龙为什么灭绝", "人为什么会做梦",
        "昨晚的球赛谁赢了", "怎么提高跑步速度", "怎么才能睡得好", "感冒了怎么办", "怎么减肥",
        "怎么提高记忆力", "你是谁", "你叫什么名字", "你是机器人吗", "你多大了",
        "你有男朋友吗", "你相信外星人吗", "世界上最高的山是哪座", "海水为什么是咸的", "为什么天空是蓝色的",
        "猫为什么怕水", "你会唱歌吗", "你会弹钢琴吗", "月亮为什么会变形", "星星为什么会发光",
        "人为什么要睡觉", "什么是人工智能", "鲸鱼是鱼吗", "番茄是水果吗", "一天有多少小时",
    ),
    "none_request": (
        "讲个笑话", "说个冷笑话", "讲个故事", "讲个有趣的事", "推荐一部电影",
        "推荐一首歌", "推荐一个好玩的游戏", "推荐一个旅游城市", "写一首诗", "写一段祝福语",
        "起个名字", "写一句励志的话", "写一个冒泡排序", "写一份简历", "翻译一段话",
        "订一张机票", "叫一辆车", "解释一下机器学习", "解释一下递归", "教我做红烧肉",
    ),
    "none_request_prefix": (
        "", "帮我", "可以帮我", "麻烦帮我", "能帮我", "顺便帮我", "你好，帮我",
        "另外帮我", "再帮我", "请帮我",
    ),
    "none_greeting": (
        "你好", "您好", "在吗", "有人在吗", "哈喽", "hi", "hello", "早上好", "中午好",
        "晚上好", "早安", "晚安", "嗨", "在不在", "有人吗", "你好呀", "您好呀",
        "哈喽哈喽", "早上好呀", "晚上好呀",
    ),
    "none_thanks": (
        "谢谢", "谢谢你", "感谢", "非常感谢", "多谢", "辛苦了", "麻烦你了", "感谢你的帮助",
        "太感谢了", "谢谢客服", "好的谢谢", "明白了谢谢", "收到谢谢", "感谢解答", "多谢帮忙",
        "谢谢啦", "感谢感谢", "辛苦啦", "太谢谢了", "谢谢你的耐心",
    ),
    "none_farewell": (
        "拜拜", "再见", "下次聊", "先这样", "我走了", "回头见", "拜拜啦", "再会", "结束吧",
        "不用了", "不用了谢谢", "没别的事了", "就这样吧", "先下了", "挂了", "下次再问",
        "好的再见", "谢谢再见", "拜拜晚安", "再联系",
    ),
    "none_ack": (
        "好的", "好", "嗯", "嗯嗯", "知道了", "明白了", "收到", "行", "可以", "没问题",
        "好的好的", "明白了谢谢", "知道了谢谢", "收到收到", "好嘞", "行吧", "可以可以",
        "晓得了", "了解", "OK",
    ),
    "none_identity": (
        "你是谁", "你叫什么名字", "你是机器人吗", "你多大了", "你是男是女", "你有名字吗",
        "你是真人吗", "你从哪里来", "你是什么模型", "你是谁开发的", "你会什么", "你能做什么",
        "你有什么功能", "你聪明吗", "你累不累", "你需要休息吗", "你会学习吗", "你有感情吗",
        "你喜欢什么", "你住在哪里",
    ),
    "policy_prefix": (
        "", "请问", "我想问一下，", "麻烦问一下，", "我想了解", "你们平台",
        "另外想问一下，", "再确认一下，", "客服你好，", "你好，", "打扰一下，",
        "顺便问一下，", "关于这个，",
    ),
    "service_prefix": (
        "", "请问", "帮我查一下，", "我想问一下，", "麻烦看一下，", "客服你好，",
        "你好，", "另外，", "再问一下，", "顺便问一下，",
    ),
}


@dataclass(frozen=True, slots=True)
class Template:
    pattern: str
    intent: str
    difficulty: str = "easy"


TEMPLATES: dict[SkillCode, tuple[Template, ...]] = {
    SkillCode.PRODUCT_SERVICE: (
        Template("帮我找一款{price}元以内的{product}", "product_search"),
        Template("帮我推荐一款{price}元以内的{product}", "product_search"),
        Template("预算{price}元，想买{product}", "product_search"),
        Template("这个{feature_phrase}吗", "product_feature"),
        Template("{color_product}有{color}的吗", "product_variant"),
        Template("这款{spec_phrase}是多少", "product_spec"),
        Template("我想买一双{shoe_size}码的篮球鞋", "product_variant"),
        Template("我想买一件{clothes_size}码的羽绒服", "product_variant"),
        Template("{scene_suitable}吗", "product_feature"),
        Template("有没有{scene_recommend}", "product_recommend"),
        Template("这个{product}有哪些颜色", "product_variant"),
        Template("这个{product}多少钱", "product_price"),
        Template("{product}有货吗", "product_stock"),
        Template("最近{product}有什么优惠", "product_promotion"),
    ),
    SkillCode.ORDER_SERVICE: (
        Template("订单 {order_id}现在是什么状态", "order_status"),
        Template("帮我查一下{time}买的订单", "order_list"),
        Template("我要取消订单 {order_id}", "order_cancel"),
        Template("订单 {order_id}能改收货地址吗", "order_address"),
        Template("订单 {order_id}的金额是多少", "order_amount"),
        Template("我{time}下的单怎么还没发货", "order_shipment", "medium"),
        Template("订单 {order_id}买了哪些东西", "order_items"),
        Template("我想把订单 {order_id}的地址改一下", "order_address"),
        # 带口语前缀的变体，用于扩量并保持自然度。
        Template("{service_prefix}订单 {order_id}现在是什么状态", "order_status"),
        Template("{service_prefix}我要取消订单 {order_id}", "order_cancel"),
        Template("{service_prefix}订单 {order_id}能改收货地址吗", "order_address"),
        Template("{service_prefix}订单 {order_id}的金额是多少", "order_amount"),
        Template("{service_prefix}订单 {order_id}买了哪些东西", "order_items"),
    ),
    SkillCode.LOGISTICS_SERVICE: (
        Template("订单 {order_id}的物流到哪了", "logistics_tracking"),
        Template("我的{product}快递怎么还没到", "logistics_eta", "medium"),
        Template("帮我查一下订单 {order_id}的运单号", "logistics_tracking"),
        Template("快递显示{logistics_status}是什么意思", "logistics_status"),
        Template("我的包裹{logistics_issue}了", "logistics_exception", "medium"),
        Template("订单 {order_id}发的是哪家快递", "logistics_carrier"),
        Template("订单 {order_id}什么时候能送到", "logistics_eta", "medium"),
        Template("{service_prefix}订单 {order_id}的物流到哪了", "logistics_tracking"),
        Template("{service_prefix}订单 {order_id}的运单号是多少", "logistics_tracking"),
        Template("{service_prefix}订单 {order_id}什么时候能送到", "logistics_eta"),
        Template("{service_prefix}订单 {order_id}发的是哪家快递", "logistics_carrier"),
        Template("{service_prefix}我的{product}快递怎么还没到", "logistics_eta"),
    ),
    SkillCode.AFTER_SALES_SERVICE: (
        Template("我{time}申请退款，怎么还没到账", "after_sales_refund", "medium"),
        Template("订单 {order_id}的退货进度到哪了", "after_sales_progress"),
        Template("售后单 {as_id}现在是什么状态", "after_sales_progress"),
        Template("我的退款{after_sales_issue}", "after_sales_issue", "medium"),
        Template("订单 {order_id}的换货什么时候寄出", "after_sales_progress"),
        Template("我{time}申请退货，还没人审核", "after_sales_progress", "medium"),
        Template("订单 {order_id}的售后申请通过了吗", "after_sales_progress"),
        Template("{service_prefix}订单 {order_id}的退货进度到哪了", "after_sales_progress"),
        Template("{service_prefix}订单 {order_id}的售后申请通过了吗", "after_sales_progress"),
        Template("{service_prefix}订单 {order_id}的换货什么时候寄出", "after_sales_progress"),
        Template("{service_prefix}我的退款{after_sales_issue}", "after_sales_issue"),
        Template("{service_prefix}售后单 {as_id}现在是什么状态", "after_sales_progress"),
    ),
    SkillCode.POLICY_SERVICE: (
        Template("{policy_topic}的规则是什么", "policy_rule"),
        Template("退款一般{duration}到账", "policy_refund"),
        Template("{policy_topic}怎么计算", "policy_rule"),
        Template("支持{policy_topic}吗", "policy_rule"),
        Template("{policy_topic}有什么要求", "policy_rule"),
        Template("你们平台关于{policy_topic}是怎么规定的", "policy_rule"),
        # 50 个通用规则问法 × 13 个口语前缀，覆盖 policy 的多样性。
        Template("{policy_prefix}{policy_question}", "policy_rule"),
    ),
    SkillCode.NONE: (
        Template("你好", "greeting"),
        Template("在吗", "greeting"),
        Template("谢谢", "thanks"),
        Template("你是谁", "identity"),
        Template("今天天气怎么样", "off_topic"),
        Template("给我讲个笑话", "off_topic"),
        Template("你能帮我写一首诗吗", "off_topic"),
        Template("你们公司在哪里", "off_topic"),
        Template("拜拜", "farewell"),
        # 寒暄、感谢、告别、确认、身份类短句。
        Template("{none_greeting}", "greeting"),
        Template("{none_thanks}", "thanks"),
        Template("{none_farewell}", "farewell"),
        Template("{none_ack}", "acknowledgement"),
        Template("{none_identity}", "identity"),
        # 50 个非电商问题 × 10 个问句框架。
        Template("{none_question}", "off_topic"),
        Template("请问{none_question}", "off_topic"),
        Template("我想问一下，{none_question}", "off_topic"),
        Template("我想知道{none_question}", "off_topic"),
        Template("麻烦说一下{none_question}", "off_topic"),
        Template("顺便问一下，{none_question}", "off_topic"),
        Template("对了，{none_question}", "off_topic"),
        Template("{none_question}呢", "off_topic"),
        Template("另外，{none_question}", "off_topic"),
        Template("关于这个，{none_question}", "off_topic"),
        # 20 个非电商请求 × 10 个口语前缀。
        Template("{none_request_prefix}{none_request}", "off_topic"),
    ),
}


def _iter_pattern_values(pattern: str):
    """按 pattern 中出现的槽位顺序生成笛卡尔积。"""

    names = []
    for name in SLOTS:
        if "{" + name + "}" in pattern:
            names.append(name)
    if not names:
        yield {}
        return
    for values in product(*(SLOTS[name] for name in names)):
        yield dict(zip(names, values, strict=True))


def iter_template_texts(label: SkillCode, limit: int | None = None):
    """迭代某个标签的模板文本，去重后最多返回 ``limit`` 条。"""

    seen: set[str] = set()
    emitted = 0
    for template in TEMPLATES[label]:
        for values in _iter_pattern_values(template.pattern):
            text = template.pattern.format(**values)
            if text in seen:
                continue
            seen.add(text)

            # 按“模板 + 主槽位值”分组：同一商品/订单号/政策主题的变体放在同一
            # split，避免近似重复跨训练集和测试集造成评估虚高。
            primary_name = next(iter(values), None)
            primary_value = values[primary_name] if primary_name else ""
            group = (
                f"template:{template.intent}:{primary_name}:{primary_value}"
                if primary_name
                else f"template:{template.intent}"
            )
            yield {
                "text": text,
                "intent": template.intent,
                "difficulty": template.difficulty,
                "group": group,
            }
            emitted += 1
            if limit is not None and emitted >= limit:
                return
