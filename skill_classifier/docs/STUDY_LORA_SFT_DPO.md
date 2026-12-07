# LoRA SFT 与 DPO 实战学习文档

> 本文只讲“这次项目是怎么做的、为什么这样做”，不讲解代码。
>
> 项目：电商客服技能码路由（6 分类），基座 Qwen3-0.6B，LoRA SFT + DPO。

---

## 0. 先看全局

这次做的是一个“文本 → 有限标签”的任务：

```
用户消息 → 6 个技能码之一
product_service / order_service / logistics_service
/ after_sales_service / policy_service / none
```

整个流程分两阶段：

```
数据构造
  ↓
LoRA SFT：学会“输入 → 正确技能码”
  ↓
独立测试集评估
  ↓
LoRA DPO：学会“正确技能码 > 易混淆技能码”
  ↓
独立测试集评估 + JevK5 路由对比
```

核心数字先记住：

| 项目 | 数值 |
|---|---|
| SFT 数据 | 4,002 条（train 3,408 / dev 296 / test 298） |
| DPO 数据 | 1,500 对（train 1,340 / dev 80 / test 80） |
| 基座 | Qwen3-0.6B |
| LoRA 可训练参数 | 10,092,544（1.68%） |
| SFT 测试准确率 | 98.32% |
| DPO 测试准确率 | 97.65% |
| JevK5 单独准确率 | 93.96% |

---

# 第一部分：LoRA SFT

## 1. SFT 是什么

SFT（Supervised Fine-Tuning，监督微调）就是：

> 给模型看大量“输入 → 正确输出”的样本，让它学会这个任务。

这次不是让模型自由聊天，而是让它只输出一个技能码。例如：

```
输入：订单 ORDER_002 能改收货地址吗
输出：order_service
```

训练时只计算“输出部分”的损失，不计算系统提示词和用户消息的损失。这样模型学的是“怎么回答”，不是“怎么重复问题”。

---

## 2. 为什么用 LoRA，而不是全量微调

全量微调会更新 0.6B 的全部参数：

- 显存占用高；
- 每个任务要存一份完整模型；
- 容易破坏基座原有的语言能力；
- 训练和部署成本都更高。

LoRA 的做法是：

- 冻结基座模型；
- 在部分线性层旁边加一对低秩矩阵；
- 只训练这对小矩阵；
- 推理时把 LoRA 权重合并或单独加载。

这次配置：

| 项目 | 值 |
|---|---|
| r（秩） | 16 |
| alpha | 32 |
| dropout | 0.05 |
| 作用层 | q/k/v/o + gate/up/down |
| 可训练参数 | 10,092,544 |
| 占基座比例 | 1.68% |
| 适配器大小 | 约 39MB |

**一句话：只训练 1.68% 的参数，就能让 0.6B 模型学会 6 分类任务。**

---

## 3. 数据准备

### 3.1 标签设计

6 个标签，边界要写清楚：

| 标签 | 边界 |
|---|---|
| product_service | 商品搜索、详情、规格、价格、库存 |
| order_service | 订单列表/详情、状态、金额、取消、改地址 |
| logistics_service | 发货进度、快递公司、运单号、轨迹、异常 |
| after_sales_service | 用户实际发起的退款/退货/换货及进度 |
| policy_service | 平台通用规则、政策、帮助说明 |
| none | 寒暄、非电商、信息不足 |

最容易混的边界：

- “我的订单到哪了” → logistics
- “我的订单什么状态” → order
- “退款一般多久到账” → policy
- “我的退款到哪一步了” → after_sales

### 3.2 数据格式

SFT 最终只保留两个字段：

```
prompt      = 用户消息（可带最近一轮上下文）
completion  = 技能码
```

系统提示词不写进每条数据，而是训练时统一注入。这样做的好处：

- 数据文件短、可读；
- 改提示词不需要重新生成几千条数据；
- 训练和推理使用同一套提示词。

### 3.3 数据构造方式

没有真实客服日志，所以用三种方式构造：

1. **人工种子**：每个标签 17 条常规问法 + 3 条上下文问法。
2. **槽位模板**：商品、价格、订单号、物流状态、政策主题、非电商问题等做组合扩展。
3. **难例方向**：针对容易混的标签对，专门生成 boundary 样本。

最终扩量到：

- SFT 4,002 条；
- DPO 1,500 对。

### 3.4 防泄漏

这是数据部分最重要的细节：

- 按“模板组/主槽位”切分，不按单条随机切；
- 同一模板的近似变体只进一个 split；
- 最终测试集与训练集、DPO 全部分割都不重叠；
- DPO 生成时显式排除 SFT test 的 prompt。

否则测试集会“见过类似问法”，准确率虚高。

---

## 4. 训练前的关键配置

### 4.1 基座与 chat template

- 基座：Qwen3-0.6B；
- 使用官方 chat template；
- **关闭 thinking 模式**，避免模型输出额外推理内容。

### 4.2 max_length 为什么是 1024

系统提示词约 718 个中文字符。如果 max_length 只有 512，可能把 assistant 的标签截断，模型学不到完整输出。

所以这次设为 1024，给系统提示词、用户消息和标签留足空间。

### 4.3 assistant_only_loss

只对 assistant 的回答计算 loss，system 和 user 部分不计算。

好处：

- 模型专注学习“输出技能码”；
- 不会被要求复述系统提示词；
- 和推理时的目标一致。

### 4.4 关键超参数

| 参数 | 值 | 原因 |
|---|---|---|
| epochs | 3 | 先观察是否过拟合 |
| batch size | 32 | 5090 32GB 显存充足 |
| learning rate | 2e-4 | LoRA 常用学习率 |
| bf16 | 是 | 5090 支持，省显存 |
| gradient checkpointing | 是 | 进一步省显存 |
| eval | 每个 epoch | 观察收敛和过拟合 |
| save best | 是 | 保存 eval_loss 最低的 epoch |

---

## 5. 训练过程与结果

### 5.1 训练规模

- train 3,408 条；
- batch 32；
- 107 步/epoch；
- 3 epochs = 321 步；
- 总耗时 289.06 秒。

### 5.2 逐 epoch

| epoch | 耗时 | steps | 平均 train loss | eval_loss |
|---:|---:|---:|---:|---:|
| 1 | 94.58s | 107 | 0.039955 | **0.040248** |
| 2 | 93.76s | 107 | 0.000019 | 0.044370 |
| 3 | 93.68s | 107 | 0.000012 | 0.044806 |

### 5.3 怎么读这组数

- epoch 1：train loss 和 eval loss 都在下降，模型学到了任务。
- epoch 2/3：train loss 接近 0，但 eval loss 反而上升。
- 这说明模型开始“背训练集”，而不是学通用规律。
- 所以最佳模型是 epoch 1，训练框架自动保存了 eval_loss 最低的权重。

**这就是“早停/保存最佳模型”的意义：不是训练越久越好。**

### 5.4 资源消耗

- 峰值显存：5.37GB allocated / 5.54GB reserved；
- 训练吞吐：约 36 samples/s；
- 适配器只有 39MB。

---

## 6. 独立测试集评估

SFT 在 298 条独立测试集上：

| 指标 | 数值 |
|---|---:|
| Accuracy | 98.32% |
| Macro-F1 | 98.33% |

分类别看：

- product / order / logistics 很强；
- after_sales、policy、none 是弱项；
- 5 条错误里，after_sales→policy、none→policy 是主要模式。

注意：

- 训练日志里的 99.68% 是 **token 级准确率**；
- 测试报告的 98.32% 是 **标签级准确率**；
- 面试时要说清楚，不要混用。

---

## 7. SFT 常见坑

1. **max_length 太短**：assistant 标签被截断，模型学不到完整输出。
2. **thinking 模式没关**：模型输出额外推理 tokens，标签可能被淹没。
3. **chat template 不匹配**：训练和推理格式不一致，效果会掉。
4. **数据泄漏**：同一模板的变体跨 train/test，评估虚高。
5. **只看 train loss**：train loss 趋近 0 不代表模型更好，要看 eval loss。
6. **不保存最佳模型**：最后一个 epoch 可能已经过拟合。
7. **把 token 准确率当标签准确率**：两者不是一回事。

---

## 8. SFT 复盘清单

做完一次 SFT，至少要能回答：

- 数据多少条？怎么切分？有没有泄漏？
- 基座是什么？为什么选它？
- LoRA 的 r/alpha/target modules 是多少？可训练参数多少？
- max_length 为什么这么设？
- 训练几个 epoch？为什么？
- 每个 epoch 的 train loss / eval loss 是多少？
- 最佳 epoch 是哪一轮？为什么？
- 峰值显存多少？
- 独立测试集准确率和 Macro-F1 是多少？
- 错误主要集中在哪些类别？

---

# 第二部分：DPO

## 9. DPO 是什么

DPO（Direct Preference Optimization，直接偏好优化）是：

> 给模型看“同一个输入下，哪个回答更好、哪个更差”，让模型提高 chosen 的概率、降低 rejected 的概率。

它不是在线的强化学习，不需要奖励模型，也不需要 PPO。

这次的形式：

```
prompt   = 用户消息
chosen   = 正确技能码
rejected = 易混淆的错误技能码
```

例如：

```
prompt   = 我的订单现在是什么状态
chosen   = order_service
rejected = logistics_service
```

---

## 10. 为什么 DPO 必须在 SFT 之后

- SFT 先让模型学会“输入 → 正确标签”；
- DPO 再让模型学会“在两个相近标签里，为什么选 A 不选 B”。

如果模型还没有基础分类能力，直接做 DPO 没有意义。

这次的做法：

- 策略模型：SFT 适配器（可训练）；
- 参考模型：SFT 适配器的冻结副本；
- DPO 让策略模型在不偏离参考模型太远的前提下，提高 chosen、降低 rejected。

---

## 11. DPO 数据

### 11.1 规模

| 数据集 | train | dev | test | 合计 |
|---|---:|---:|---:|---:|
| DPO | 1,340 | 80 | 80 | 1,500 |

### 11.2 10 个易混淆方向

- order ↔ logistics
- after_sales ↔ policy
- order ↔ after_sales
- product ↔ none
- logistics ↔ after_sales
- policy ↔ order

每个方向约 134 条 train、8 条 dev、8 条 test。

### 11.3 数据质量要求

- chosen 必须是正确标签；
- rejected 必须是“看起来像、但不该选”的标签；
- chosen 和 rejected 不能相同；
- prompt 不能跨 split 泄漏；
- DPO 生成时排除 SFT test，保证最终评估干净。

---

## 12. DPO 的关键参数

| 参数 | 值 | 含义 |
|---|---|---|
| beta | 0.1 | 控制策略偏离参考模型的程度 |
| learning rate | 5e-6 | DPO 通常比 SFT 小 |
| batch size | 16 | 显存和稳定性平衡 |
| epochs | 1 | 先观察一轮 |
| max_length | 1024 | 系统提示词较长 |

beta 的直觉：

- beta 太小：模型可以大幅偏离参考模型，容易过优化；
- beta 太大：模型不敢偏离，学不到偏好；
- 0.1 是常见起点。

---

## 13. DPO 训练结果

### 13.1 规模与耗时

- train 1,340 对；
- batch 16；
- 84 步；
- 1 epoch；
- 训练 79.08 秒，总计 81.5 秒；
- 峰值显存 3.29GB allocated / 3.76GB reserved。

### 13.2 损失与偏好指标

| 指标 | 值 |
|---|---:|
| avg_train_loss | 0.372608 |
| eval_loss | 0.248876 |
| rewards/chosen | -0.020255 |
| rewards/rejected | -1.327013 |
| rewards/accuracies | **1.0** |
| rewards/margins | **1.306758** |
| logps/chosen | -0.271902 |
| logps/rejected | -30.560059 |

怎么读：

- `rewards/accuracies = 1.0`：80 条 eval 偏好对全部排序正确；
- `rewards/margins = 1.31`：chosen 和 rejected 的差距被拉大；
- `logps/rejected = -30.56`：模型对 rejected 标签的概率被压得很低。

这说明 **DPO 在偏好对上学得很好**。

---

## 14. DPO 的独立测试结果

| 模型 | Accuracy | Macro-F1 |
|---|---:|---:|
| SFT | **98.32%** | **98.33%** |
| DPO | 97.65% | 97.67% |

DPO 没有提升总体准确率，反而略降。

分类别看：

- DPO 修好了 order/logistics 边界（两个都到 100%）；
- 但 after_sales recall 从 95.83% 降到 91.67%；
- policy precision 从 92.59% 降到 87.72%；
- none recall 从 96% 降到 94%。

原因：

- DPO 数据覆盖不足；
- policy 被推得过高；
- 偏好对上学得好，不代表独立分类测试更好。

**这是 DPO 最重要的教训：偏好准确率 ≠ 下游任务准确率。**

---

## 15. DPO 常见坑

1. **只看偏好对 accuracy**：100% 不代表分类准确率提升，必须用独立测试集。
2. **chosen/rejected 质量差**：rejected 不够“像”，模型学不到边界。
3. **beta 太小**：过度优化，policy 类被推高。
4. **学习率太大**：DPO 比 SFT 更敏感，通常用 1e-6 到 5e-6。
5. **epoch 太多**：DPO 很容易过拟合偏好对。
6. **参考模型处理错误**：LoRA DPO 需要冻结的参考适配器。
7. **用 DPO test 当最终评估**：最终评估要用独立的分类测试集。
8. **数据方向不均衡**：某些易混淆方向覆盖不足，会带来新的偏差。

---

## 16. DPO 复盘清单

做完一次 DPO，至少要能回答：

- SFT 适配器是什么？参考模型怎么来的？
- DPO 数据多少对？覆盖哪些易混淆方向？
- chosen/rejected 怎么构造？怎么防泄漏？
- beta、lr、batch、epoch 是多少？为什么？
- 训练多少步？耗时多少？峰值显存多少？
- rewards/accuracies、rewards/margins 是多少？
- 独立测试集准确率是多少？比 SFT 高还是低？
- 如果下降，是哪些类别下降？为什么？
- 下一轮会怎么改数据或超参数？

---

## 17. 一句话总结

- **LoRA SFT**：用 1.68% 的可训练参数，让 0.6B 模型学会 6 分类；epoch 1 收敛，epoch 2–3 过拟合。
- **DPO**：在 SFT 基础上学偏好，偏好对上 100% 正确，但独立测试从 98.32% 降到 97.65%，说明 DPO 不是必然提升准确率，必须用独立测试集验证。
- **最终选择**：生产用 SFT 适配器，DPO 保留为对照实验。
