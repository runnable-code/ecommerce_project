# 技能码小模型实验报告

> 任务：电商客服技能码路由（6 分类），用 LoRA SFT + DPO 训练 Qwen3-0.6B，并与 JevK5 决策模型做一致性裁决。
>
> 日期：2026-11-14
>
> 说明：DPO 是偏好优化（Direct Preference Optimization），不是在线强化学习；本文按“SFT → DPO 两阶段”表述。

---

## 1. 结论摘要

| 项目 | 结果 |
|---|---|
| 小模型 | Qwen3-0.6B + LoRA |
| LoRA 可训练参数 | 10,092,544（占 0.6B 的 **1.68%**） |
| 适配器大小 | 约 39MB |
| SFT 训练 | 4,002 条，3 epochs，321 步，289.06 秒 |
| DPO 训练 | 1,340 对，1 epoch，84 步，79.08 秒 |
| SFT 独立测试 | **Accuracy 98.32%，Macro-F1 98.33%** |
| DPO 独立测试 | Accuracy 97.65%，Macro-F1 97.67% |
| JevK5 单独 | Accuracy 93.96% |
| JevK5 + 小模型一致率 | 92.95%（277/298） |
| 一致分支准确率 | 99.64%（276/277） |
| 双错率 | 0.36%（1/277） |
| 不一致率 | 7.05%（21/298） |
| 不一致时小模型 / JevK5 | 80.95% / 19.05% |
| 小模型 5 个错误中置信度 >0.96 | **4 条** |
| 其中属于 JevK5 分歧 | **4 条** |
| LLM 裁决 oracle 上限（两候选） | 99.66% |
| 默认规则 oracle 上限（可含第三标签） | 100% |

**最终建议：**

- 生产小模型使用 **SFT 适配器**（98.32%），DPO 适配器（97.65%）保留为对照实验。
- 路由默认采用：**不一致 → 大模型；一致且 min(置信度) >= 0.85 → 共同技能码；一致但低置信 → 大模型。**
- **不要用“小模型高置信”直接覆盖 JevK5 的分歧**：小模型 5 个错误里 4 个置信度 >0.96，且这 4 个全部是 JevK5 分歧样本。JevK5 的分歧信号比小模型的置信度更可靠。
- `local_primary=True`（小模型置信度 >=0.9 直接采用）只作为成本敏感场景的可选模式：LLM 调用从约 22 条降到 2 条，但 oracle 从 99.66% 降到 98.66%。
- JevK5 是 TypeSafe Jev 的**开源实现（Qwen 权重）**，不是官方 Jev；报告中必须写清楚。

---

## 2. 数据

### 2.1 标签

| 标签 | 含义 |
|---|---|
| `product_service` | 商品搜索、详情、规格、价格、库存 |
| `order_service` | 订单列表/详情、状态、金额、取消、改地址 |
| `logistics_service` | 发货进度、快递公司、运单号、轨迹、配送异常 |
| `after_sales_service` | 用户实际发起的退款/退货/换货申请及进度 |
| `policy_service` | 平台通用规则、政策、帮助说明 |
| `none` | 寒暄、非电商、信息不足 |

### 2.2 规模与切分

| 数据集 | train | dev | test | 合计 |
|---|---:|---:|---:|---:|
| SFT | 3,408 | 296 | 298 | **4,002** |
| DPO | 1,340 | 80 | 80 | **1,500** |

- SFT 每类约 568 train / 49 dev / 50 test。
- DPO 覆盖 10 个易混淆方向，每个方向 134 train / 8 dev / 8 test。
- **最终评测集：`data/sft/test.jsonl`（298 条）**，与 SFT train/dev、DPO 全部分割均无重叠。
- 全量校验：跨 split prompt 泄漏 0，split 内重复 prompt 0，`chosen != rejected` 0。

### 2.3 构造方式

- 人工种子：每个标签 17 条常规 + 3 条上下文，共 120 条样本。
- 槽位模板：商品、价格、订单号、物流状态、政策主题、非电商问题等。
- DPO 难例：10 个方向，包括 order↔logistics、after_sales↔policy、order↔after_sales、product↔none、logistics↔after_sales、policy↔order。
- 防泄漏：按模板组/主槽位切分，同一模板的近似变体不跨 train/dev/test。
- 局限：全部为合成数据，未使用真实客服日志。

### 2.4 SFT 数据格式

```json
{"prompt": "订单 ORDER_002 能改收货地址吗", "completion": "order_service"}
```

### 2.5 DPO 数据格式

```json
{"prompt": "退款为什么被拒绝了", "chosen": "after_sales_service", "rejected": "policy_service"}
```

系统提示词统一由代码注入，训练文件不重复携带。

---

## 3. 模型与训练配置

### 3.1 环境

| 项目 | 版本 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 32GB |
| Python | 3.12.3 |
| PyTorch | 2.8.0+cu128 |
| transformers | 5.23.0 |
| TRL | 1.17.1 |
| PEFT | 0.21.3 |
| datasets | 5.2.0 |

### 3.2 LoRA

| 项目 | 值 |
|---|---|
| r | 16 |
| alpha | 32 |
| dropout | 0.05 |
| target_modules | q/k/v/o + gate/up/down |
| 可训练参数 | 10,092,544 |
| 占基座比例 | 1.6821% |
| 适配器大小 | 39MB |

### 3.3 关键超参数

| 项目 | SFT | DPO |
|---|---|---|
| max_length | 1024 | 1024 |
| epochs | 3 | 1 |
| batch size | 32 | 16 |
| effective batch | 32 | 16 |
| learning rate | 2e-4 | 5e-6 |
| beta | - | 0.1 |
| bf16 | 是 | 是 |
| gradient checkpointing | 是 | 是 |
| seed | 42 | 42 |

> 系统提示词约 718 个中文字符，因此 `max_length` 从 512 提高到 1024，避免截断 assistant 标签。

---

## 4. SFT 训练结果

### 4.1 总体

| 项目 | 值 |
|---|---|
| 训练集 | 3,408 |
| epochs | 3 |
| steps/epoch | 107 |
| total steps | 321 |
| 总耗时 | 289.06 秒 |
| 峰值显存 | 5.37GB allocated / 5.54GB reserved |

### 4.2 逐 epoch

| epoch | 耗时 | steps | avg_train_loss | eval_loss | eval_token_accuracy |
|---:|---:|---:|---:|---:|---:|
| 1 | 94.58s | 107 | 0.039955 | **0.040248** | 0.996798 |
| 2 | 93.76s | 107 | 0.000019 | 0.044370 | 0.996798 |
| 3 | 93.68s | 107 | 0.000012 | 0.044806 | 0.996798 |

**结论：epoch 1 后已收敛。** 继续训练时 train loss 趋近 0，但 eval loss 从 0.04025 上升到 0.04481，属于过拟合。`load_best_model_at_end=True` 保存了 epoch 1 的最佳权重。

- 收敛判断：以 eval_loss 为准，连续 2 次评估没有超过 1e-4 的改善 → `converged=true`。
- 最佳 eval_loss：0.040248（epoch 1，step 107）。
- 注意：`eval_token_accuracy` 是 token 级准确率，不是标签级准确率。

---

## 5. DPO 训练结果

### 5.1 总体

| 项目 | 值 |
|---|---|
| 训练对 | 1,340 |
| epochs | 1 |
| steps | 84 |
| 总耗时 | 81.5 秒（训练 79.08 秒） |
| avg_train_loss | 0.372608 |
| eval_loss | 0.248876 |
| 峰值显存 | 3.29GB allocated / 3.76GB reserved |

### 5.2 偏好指标

| 指标 | 值 |
|---|---:|
| rewards/chosen | -0.020255 |
| rewards/rejected | -1.327013 |
| rewards/accuracies | **1.0** |
| rewards/margins | **1.306758** |
| logps/chosen | -0.271902 |
| logps/rejected | -30.560059 |

**结论：DPO 在 80 条 eval 偏好对上排序准确率 100%，margin 1.31，偏好被明显拉开。**
但只有 1 个 epoch、1 个评估点，`converged=false` 不能说明收敛；需要多 epoch 或 step 级评估才能判断。

---

## 6. 独立测试集评估

测试集：`data/sft/test.jsonl`，298 条。

### 6.1 总体

| 模型 | Accuracy | Macro-F1 |
|---|---:|---:|
| SFT | **98.32%** | **98.33%** |
| DPO | 97.65% | 97.67% |

### 6.2 分类别

| 类别 | SFT P/R/F1 | DPO P/R/F1 | 变化 |
|---|---|---|---|
| product | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 持平 |
| order | 1.00 / 0.98 / 0.99 | 1.00 / 1.00 / 1.00 | ↑ |
| logistics | 0.98 / 1.00 / 0.99 | 1.00 / 1.00 / 1.00 | ↑ |
| after_sales | 1.00 / 0.958 / 0.979 | 1.00 / 0.917 / 0.957 | ↓ |
| policy | 0.926 / 1.00 / 0.962 | 0.877 / 1.00 / 0.935 | ↓ |
| none | 1.00 / 0.96 / 0.980 | 1.00 / 0.94 / 0.969 | ↓ |

### 6.3 错误模式

- SFT 5 条错误：
  - order → logistics 1 条：`我昨天下的单怎么还没发货`
  - after_sales → policy 2 条：`我的退款审核很慢` 等
  - none → policy 2 条：`这个怎么用`、`你有什么功能`
- DPO 7 条错误：
  - after_sales → policy 4 条
  - none → policy 3 条
- DPO 修好了 order/logistics 边界，但 policy 过预测更严重，总体反而下降。

### 6.4 结论

- SFT 是当前最优单模型，生产应选 SFT。
- DPO 的 0.67pp 差距在 298 条样本上属于统计噪声，但错误模式（policy 过预测）是真实信号。
- 合成测试集接近饱和，不能直接外推生产准确率；需要真实数据 holdout。

---

## 7. JevK5 + 小模型路由对比

### 7.1 设置

- JevK5：TypeSafe Jev 开源实现（Qwen 权重），通过阿里云网关 `https://jev.market.alicloudapi.com/v1/systemone` 调用，模型 `JevK5-V0.3`。
- 小模型：SFT 适配器，298 条测试集预测。
- 对比指标：单独准确率、一致率、一致分支准确率、双错率、不一致分支准确率、oracle 上限、置信度阈值模拟。

### 7.2 结果

| 指标 | 数值 |
|---|---:|
| JevK5 单独 | 93.96% |
| 小模型单独 | **98.32%** |
| 一致率 | 92.95%（277 条） |
| 一致分支准确率 | **99.64%**（276/277） |
| 双错率 | **0.36%**（1/277） |
| 不一致率 | 7.05%（21 条） |
| 不一致时 JevK5 | 19.05%（4/21） |
| 不一致时 小模型 | **80.95%**（17/21） |
| 不一致时 oracle | 100%（21/21） |
| 模拟总准确率：Jev 兜底 | 93.96% |
| 模拟总准确率：小模型兜底 | 98.32% |
| 模拟总准确率：oracle | **99.66%** |

### 7.3 双错样本

```
prompt: 我昨天下的单怎么还没发货
gold: order_service
JevK5: logistics_service (confidence 0.830)
小模型: logistics_service (confidence 0.840)
```

这是“两个模型一致但都错”的真实案例。当前“一致就直接使用”的规则会直接采用错误技能；必须加置信度门控。

### 7.4 置信度阈值

| threshold | 一致率 | 一致分支准确率 | 总准确率（Jev 兜底） | 总准确率（oracle） |
|---:|---:|---:|---:|---:|
| 0.0 | 92.95% | 99.64% | 93.96% | 99.66% |
| 0.5 | 92.62% | 99.64% | 93.96% | 99.66% |
| 0.7 | 90.27% | 99.63% | 93.96% | 99.66% |
| 0.8 | 82.21% | 99.59% | 93.96% | 99.66% |
| 0.9 | 77.85% | **100%** | 93.96% | 99.66% |

阈值 0.9 把双错样本送进“大模型裁决”，一致分支准确率到 100%；代价是 22.2% 的样本需要 LLM 裁决。

> 阈值必须在 dev 集或真实数据上校准，不能在 test 上调。

### 7.5 小模型置信度分析与错误归因

小模型置信度高度饱和：

- 中位数 1.0，p5 0.9999，min 0.7766；
- 133/298 条恰好置信度 1.0；
- 只有 2 条置信度 < 0.9（一条是正确 `none`，0.7766；一条是双错，0.84）；
- 5 个错误中 4 个置信度 > 0.96。

| prompt | gold | 小模型 | 小模型 conf | JevK5 | 关系 |
|---|---|---|---|---:|---|---|
| 再问一下，我的退款审核很慢 | after_sales | policy | 0.9966 | after_sales (0.9704) | 分歧 |
| 请问我的退款审核很慢 | after_sales | policy | 0.9996 | after_sales (0.9703) | 分歧 |
| 这个怎么用 | none | policy | 0.9654 | none (0.5238) | 分歧 |
| 你有什么功能 | none | policy | 0.9976 | none (0.8849) | 分歧 |
| 我昨天下的单怎么还没发货 | order | logistics | 0.8400 | logistics (0.8305) | 一致（双错） |

**结论：**

- 置信度阈值只能筛出双错，筛不出另外 4 个高置信错误；
- **4/5 个小模型错误正好是 JevK5 的分歧样本**；
- JevK5 的分歧信号是比小模型置信度更好的错误检测器。

### 7.6 两种裁决策略的上限

| 模式 | 规则 | LLM 调用 | oracle 上限 |
|---|---|---:|---:|
| **默认（local_primary=False）** | 一致且 min conf >= 0.85 → 共同；否则 → LLM | 21 + 1 双错 ≈ 22（7.4%） | 99.66%（两候选）/ 100%（可含第三标签） |
| 低成本（local_primary=True） | 小模型 conf >= 0.9 → 小模型；否则按默认 | 2（0.67%） | 98.66% |

默认模式保留了原始设计：不一致交给大模型。低成本模式降低 LLM 调用，但会漏掉 4 个高置信小模型错误。

---

## 8. 修正后的裁决策略

### 8.1 角色定位

- **小模型 = 更强的单模型**：98.32%，比 JevK5 的 93.96% 高 4.36pp。
- **JevK5 = 分歧检测器**：4/5 个小模型错误出现在 JevK5 分歧样本里；不一致的 21 条里，小模型对 80.95%，JevK5 只对 19.05%，所以不一致时不能直接用 JevK5，而是交给大模型。
- **大模型 = 最终裁决者**：处理所有不一致、低置信一致、以及小模型不可用的兜底场景。

### 8.2 默认规则

```
if 两边一致 and min(置信度) >= 0.85:
    采用共同技能码
else:
    两个都弃用，交给大模型自主分析
```

**可选低成本模式：**

```
if 小模型置信度 >= 0.9:
    采用小模型
elif 两边一致 and min(置信度) >= 0.85:
    采用共同技能码
else:
    两个都弃用，交给大模型自主分析
```

默认 `local_primary=False`。低成本模式把 LLM 调用从约 22 条降到 2 条，但 298 条测试集 oracle 从 99.66% 降到 98.66%，因为会漏掉 4 个高置信小模型错误。

### 8.3 必须保留的恢复路径

即使预加载了技能，也必须：

- `load_skill` 始终可见；
- SystemMessage 明确写“工具与用户问题不匹配时立即调用 load_skill 切换”；
- 监控 `load_skill` 的实际调用率。

这解决“一致时硬限制工具范围”的风险。

### 8.4 生产监控

记录每条裁决：

- `strategy`：agreement / local_primary / llm_decide / fallback
- jev_skill、jev_confidence
- local_skill、local_confidence
- final_skill
- 最终答案是否正确（人工抽检或自动回标）

监控指标：

- 一致率、不一致率
- **双错率**
- local_primary 比例
- llm_decide 比例
- 大模型裁决后的准确率
- 小模型超时/降级率

---

## 9. 为什么用双模型

### 9.1 不是“Jev 更强”，而是“分歧有价值”

- JevK5 单独 93.96%，小模型单独 98.32%。
- 如果只看单模型，JevK5 是较弱的那个。
- 但两者一致时准确率 99.64%，一致覆盖 92.95% 的流量；不一致只占 7.05%，正好是需要人工/大模型关注的边界样本。

### 9.2 双模型提供三层价值

1. **快速路径**：92.95% 的一致样本走低成本路径，延迟低。
2. **分歧检测**：7.05% 的不一致样本被显式暴露出来，避免单模型“自信地错”。
3. **兜底与监控**：小模型不可用时 JevK5 兜底；JevK5 的分歧率可作为分布漂移信号。

### 9.3 为什么不是“小模型单独”

- 小模型单独 98.32% 已经很强，但它的 5 个错误里 **4 个置信度 >0.96**，单靠置信度阈值发现不了。
- 这 4 个高置信错误**全部是 JevK5 的分歧样本**；JevK5 提供了一个独立的错误信号，这是双模型的核心价值。
- 双模型的上限是 99.66%（两候选）/100%（可含第三标签），比小模型单独高 1.34pp/1.68pp。
- 如果大模型裁决质量不高，**直接用小模型单独**是更稳的选择；JevK5 只做监控。
- 所以双模型的合理性依赖两个前提：
  1. 大模型在 21 条不一致 + 1 条双错上能选对；
  2. 置信度阈值能把“双错”筛出来。

### 9.4 成本

- 小模型：0.6B，5.37GB 峰值显存，训练 36 samples/s；推理可独立部署，成本低。
- JevK5：API 调用，实测单条约 77–143ms。
- 大模型：默认规则约 **7.4%**（22/298：21 条不一致 + 1 条双错）；`local_primary=True` 低成本模式约 **0.67%**（2/298）。

---

## 10. 面试问答

### Q1：为什么选 0.6B 小模型？

任务本质是 6 分类路由，输入短、标签封闭、规则明确，不需要世界知识。0.6B 在合成集上达到 98.32%，训练峰值显存 5.37GB，适配器 39MB，部署成本低。更大的模型不会带来数量级提升，反而增加延迟和成本。

### Q2：为什么用 LoRA？可训练参数多少？

LoRA 只训练低秩适配器，基座冻结。可训练参数 10,092,544，占 0.6B 的 1.68%，适配器 39MB。这样可以用单张 5090、几分钟完成训练，并且一个基座可以挂多个任务的适配器。

### Q3：为什么先 SFT 再 DPO？

SFT 学习“输入 → 正确技能码”的基础映射；DPO 在 SFT 基础上学习“同一输入下，正确标签优于易混淆标签”的偏好。DPO 不是替代 SFT，必须在 SFT 之后做。

### Q4：DPO 为什么没有提升准确率？

DPO 在偏好对上 accuracy 100%、margin 1.31，但独立测试集从 98.32% 降到 97.65%。原因是偏好数据覆盖不足：它修好了 order/logistics 边界，却把 policy 推得过高，导致 after_sales/none → policy 的错误增加。这是典型的 alignment tax / 偏好数据分布不匹配。DPO 不是必然提升分类准确率，必须用独立测试集验证。

### Q5：为什么 epoch 1 就收敛？

SFT epoch 1 eval_loss 0.04025，epoch 2/3 train loss 降到 1.9e-5/1.2e-5，但 eval_loss 升到 0.04437/0.04481。说明模型已经记住训练集，继续训练是过拟合。`load_best_model_at_end` 自动保存了 epoch 1。

### Q6：怎么防止数据泄漏？

按模板组/主槽位切分，同一模板的近似变体只进一个 split；全量校验跨 split prompt 泄漏为 0；DPO 生成时排除 SFT test，保证最终评测集与 SFT train/dev、DPO 全部分割无重叠。

### Q7：没有真实日志，数据怎么构造？

人工种子 + 槽位模板 + 易混淆方向构造。每个标签 17 条常规 + 3 条上下文，DPO 覆盖 10 个方向，扩量到 SFT 4,002 / DPO 1,500。局限是合成数据分布比真实流量规整，真实准确率会低一些。

### Q8：最难的错误是什么？

两个：
1. `我的退款审核很慢`：after_sales → policy。SFT/DPO 都错，因为“退款/审核”与 policy 词汇重叠。
2. `我昨天下的单怎么还没发货`：order → logistics。JevK5 和小模型都错，置信度 0.83/0.84，是双错样本。

### Q9：为什么用双模型？JevK5 不是更弱吗？

JevK5 单独 93.96%，确实弱于小模型 98.32%。双模型的价值不是“Jev 更强”，而是**分歧检测**：

- 小模型单独 98.32%，但 5 个错误里 4 个置信度 >0.96，置信度阈值抓不到。
- 这 4 个高置信错误全部是 JevK5 的分歧样本；JevK5 提供了一个独立的错误信号。
- 92.95% 一致样本准确率 99.64%；7.05% 不一致样本交给大模型；oracle 99.66%（两候选）/100%（可含第三标签）。
- 这个收益依赖大模型裁决质量；如果大模型裁决不好，直接用小模型单独更稳。

### Q10：为什么不让高置信小模型覆盖 JevK5？

默认规则不是“JevK5 否决小模型”，而是“**不一致 → 大模型**”。大模型才是裁决者，JevK5 只是分歧信号。

不能默认让高置信小模型覆盖 JevK5，因为小模型 5 个错误里 4 个置信度 >0.96（0.9654–0.9996），而且这 4 个全部是 JevK5 分歧样本。高置信小模型覆盖会漏掉这 4 个可修复错误。

`local_primary=True`（小模型 conf >=0.9 直接采用）是可选低成本模式：LLM 调用从约 22 条降到 2 条，但 298 条测试集 oracle 从 99.66% 降到 98.66%。

### Q11：双错样本怎么处理？

`我昨天下的单怎么还没发货`，两个模型都判 logistics，置信度 0.83/0.84。加置信度门控：两模型一致但任一方置信度 < 0.85 时，按不一致处理，交给大模型。阈值 0.9 时一致分支准确率到 100%。

### Q12：阈值怎么定？

不能只在测试集上调。应在 dev 集或真实数据上做置信度校准，画 coverage-accuracy 曲线，结合 LLM 调用成本和错路由成本选阈值。

当前建议 0.85 作为“一致门控”，0.9 只作为可选 `local_primary` 模式的阈值。注意小模型置信度高度饱和（中位数 1.0，133/298 恰好 1.0），**置信度本身不足以做安全机制**；JevK5 的分歧信号更可靠。

### Q13：一致时预加载技能、限制工具，会不会让大模型无法纠错？

会有风险。修正：`load_skill` 始终可见，并在 SystemMessage 中明确“工具与用户问题不匹配时立即切换”。同时记录 `load_skill` 调用率，监控“预加载技能与用户问题不匹配”的比例。

### Q14：你怎么证明合作模式有效？

测了 298 条独立测试集：
- JevK5 单独 93.96%
- 小模型单独 98.32%
- 一致分支 99.64%
- 不一致分支小模型 80.95%、JevK5 19.05%
- oracle 上限 99.66%

结论是：小模型是更强的单模型，JevK5 是分歧检测器；默认规则是“不一致 → 大模型”。合作模式的上限比小模型高 1.34pp（两候选）或 1.68pp（可含第三标签），但需要大模型把 21 条不一致 + 1 条双错裁决好。

### Q15：JevK5 是官方 Jev 吗？

不是。JevK5 是 TypeSafe Jev 决策接口的开源实现，基于 Qwen 权重，Apache-2.0，兼容 Jev 官方 API/SDK。报告中必须写“JevK5（TypeSafe Jev 开源实现）”，不能写成官方 Jev。

### Q16：如果上线，选 SFT 还是 DPO？

选 SFT（98.32%）。DPO 97.65%，虽然 order/logistics 更好，但 after_sales/policy/none 回退，总体更差。DPO 保留为对照实验和偏好数据质量分析。

### Q17：还有什么局限？

- 合成数据，未用真实日志；298 条测试集，98.32% 的置信区间约 ±1.5pp。
- 小模型置信度高度饱和（中位数 1.0，133/298 恰好 1.0），5 个错误里 4 个置信度 >0.96；置信度阈值区分度有限。
- JevK5 是开源实现，不是官方 Jev。
- 大模型在 21 条不一致 + 1 条双错上的真实裁决准确率还没测；oracle 99.66% / 100% 是上限，不是实际值。
- DPO 只跑了 1 epoch，收敛性未充分验证。
- 阈值需要在真实数据上校准。

### Q18：下一步做什么？

1. 收集 100–300 条真实问法，人工标注，做真实 holdout。
2. 用 ai_service 实际使用的大模型，对 21 条不一致 + 1 条双错做裁决，测真实端到端准确率。
3. 做置信度校准，确定 0.85/0.9 是否合适。
4. 如果继续 DPO，补 none→policy 和“退款审核很慢”难例，调 beta/lr。
5. 生产监控双错率、不一致率、大模型裁决率。

---

## 11. 复现命令

```bash
cd skill_classifier

# 数据
PYTHONPATH=src python -m skill_classifier.generation.build_sft --mode full --per-label 667
PYTHONPATH=src python -m skill_classifier.generation.build_dpo --mode full --per-direction 150 \
  --exclude-file data/sft/test.jsonl

# SFT
PYTHONPATH=src python -m skill_classifier.training.train_sft \
  --config configs/sft_qwen3_0.6b.yaml \
  --output-dir outputs/sft_qwen3_0.6b

# DPO
PYTHONPATH=src python -m skill_classifier.training.train_dpo \
  --config configs/dpo_qwen3_0.6b.yaml \
  --output-dir outputs/dpo_qwen3_0.6b

# 评估
PYTHONPATH=src python -m skill_classifier.training.evaluate \
  --base-model /path/to/Qwen3-0.6B \
  --adapter outputs/sft_qwen3_0.6b \
  --test-file data/sft/test.jsonl \
  --output outputs/eval_sft.json

# 路由对比（JevK5 阿里云网关）
PYTHONPATH=src python -m skill_classifier.training.compare_with_jev \
  --provider alicloud \
  --test-file data/sft/test.jsonl \
  --predictions-file outputs/eval_sft_predictions.jsonl \
  --concurrency 5 \
  --request-timeout 30
```

---

## 12. 关键文件

| 文件 | 说明 |
|---|---|
| `data/sft/*.jsonl`、`data/dpo/*.jsonl` | 全量数据与样本数据 |
| `outputs/sft_qwen3_0.6b/` | SFT 适配器、tokenizer、training_report.json、metrics.jsonl |
| `outputs/dpo_qwen3_0.6b/` | DPO 适配器、训练报告 |
| `outputs/eval_sft.json`、`eval_sft_predictions.jsonl` | SFT 评估与逐样本预测 |
| `outputs/eval_dpo.json` | DPO 评估 |
| `outputs/router_comparison.json`、`router_comparison_details.jsonl` | JevK5 vs 小模型对比 |
| `outputs/jevk5_predictions.jsonl` | JevK5 逐样本预测 |
| `outputs/confidence_analysis.json` | 小模型置信度分布、阈值模拟、5 条错误归因 |
| `outputs/small_errors_with_jev.json` | 5 条小模型错误与 JevK5 预测的逐条对照 |
| `integration/skill_arbiter.py` | 裁决模块 |
| `integration/ai_service_patch.md` | 接入 ai_service 的改动清单 |
