# Skill Classifier

电商客服技能码小模型：LoRA SFT + DPO，用于在 Jev 之外提供第二个技能码判断，并与 Jev 做一致性裁决。

## 1. 它解决什么问题

现有 AI Service 由 Jev 在推理前选择一个技能码（商品/订单/物流/售后/政策）。本子项目训练一个 **0.6B 小模型**做同样的 6 分类，然后在调用大模型前做裁决：

```
JevK5 技能码 ──┐
               ├── 一致 且 min(置信度) >= 0.85 → 采用共同技能码
小模型技能码 ──┘
               一致 但任一方低置信 → 交给大模型
               不一致 → 两个都弃用，交给大模型自主分析并调用 load_skill
```

- 两边都是 `none`：视为一致，不预加载技能。
- 小模型不可用：可配置降级为仅 JevK5（默认开启）。
- **默认不让高置信小模型覆盖 JevK5 的分歧**：小模型 5 个错误中 4 个置信度 >0.96，且这 4 个全部是 JevK5 分歧样本。
- 可选 `local_primary=True`：小模型置信度 >= 0.9 时直接采用，降低 LLM 调用；测试集 oracle 从 99.66% 降到 98.66%。

## 2. 目录结构

```
skill_classifier/
├── configs/                     # 标签规则、SFT/DPO/服务配置
├── data/
│   ├── sft/                     # train/dev/test.sample.jsonl
│   ├── dpo/                     # train/dev/test.sample.jsonl
│   └── _internal/               # 生成清单（不参与训练）
├── src/skill_classifier/
│   ├── labels.py                # 6 个技能码
│   ├── prompts.py               # 系统提示词（训练/推理共用）
│   ├── schema.py                # 数据记录校验
│   ├── generation/              # 种子、模板、易混淆对、构建脚本
│   ├── training/                # SFT / DPO / 合并 / 评估
│   ├── inference/predictor.py   # 约束解码推理
│   └── service/app.py           # FastAPI 推理服务
├── integration/
│   ├── skill_arbiter.py         # 可直接复制到 ai_service 的裁决模块
│   └── ai_service_patch.md      # 接入改动清单
├── tests/
└── deploy/                      # Dockerfile / compose
```

## 3. 数据格式

训练文件只保留极简字段，系统提示词由代码注入。

**SFT**
```json
{"prompt": "我昨天买的耳机怎么还没到，物流一直不动", "completion": "logistics_service"}
```

**DPO**
```json
{"prompt": "我申请退款三天了，怎么还没到账", "chosen": "after_sales_service", "rejected": "policy_service"}
```

- `prompt` 可包含上下文，例如 `上一轮客服：...\n用户：...`。
- `completion/chosen/rejected` 只输出裸技能码。
- 生成、去重、切分、难度等信息在 `data/_internal/*_manifest.jsonl`，不参与训练。

## 4. 快速开始

### 4.1 环境

```bash
cd skill_classifier
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e .[train]       # 训练
# 或仅推理：pip install -e .[serve]
```

> **RTX 5090 注意**：5090 是 Blackwell（sm_120），需要 CUDA 12.8+ 对应的 PyTorch。
> 如果默认源装到的 torch 不支持 sm_120，会报 “no kernel image is available”。
> 建议显式安装 cu128 轮子：
>
> ```bash
> pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
> ```

### 4.2 生成样本数据

```bash
# Git Bash
PYTHONPATH=src python -m skill_classifier.generation.build_sft --mode sample
PYTHONPATH=src python -m skill_classifier.generation.build_dpo --mode sample
```

产出：

| 数据集 | train | dev | test | 合计 |
|---|---:|---:|---:|---:|
| SFT | 84 | 18 | 18 | 120 |
| DPO | 40 | 10 | 10 | 60 |

### 4.3 正式训练集（已生成）

| 数据集 | train | dev | test | 合计 |
|---|---:|---:|---:|---:|
| SFT | 3,408 | 296 | 298 | 4,002 |
| DPO | 1,340 | 80 | 80 | 1,500 |

如需重新生成：

```bash
PYTHONPATH=src python -m skill_classifier.generation.build_sft --mode full --per-label 667
PYTHONPATH=src python -m skill_classifier.generation.build_dpo --mode full --per-direction 150 \
  --exclude-file data/sft/test.jsonl
```

`--exclude-file data/sft/test.jsonl` 保证 DPO 不使用最终评测集的 prompt。最终评估请使用
`data/sft/test.jsonl`，它与 SFT train/dev、DPO 全部分割均无重叠。

若继续扩大规模，可配置 `DEEPSEEK_API_KEY` 后加 `--augment`，用 LLM 对种子问法做同义改述：

```bash
export DEEPSEEK_API_KEY=...
PYTHONPATH=src python -m skill_classifier.generation.build_sft --mode full --per-label 1000 --augment
PYTHONPATH=src python -m skill_classifier.generation.build_dpo --mode full --per-direction 250 --augment
```

改述数据必须人工抽检，确认意图未变、未新增业务事实。

### 4.4 训练

```bash
PYTHONPATH=src python -m skill_classifier.training.train_sft --config configs/sft_qwen3_0.6b.yaml
PYTHONPATH=src python -m skill_classifier.training.train_dpo --config configs/dpo_qwen3_0.6b.yaml
```

- SFT：`SFTConfig(assistant_only_loss=True)`，Qwen3 的 chat template 由 TRL 自动适配。
- DPO：以 SFT 适配器为策略模型，`ref_model=None` 时 TRL 自动复制冻结的 `ref` 适配器。
- 训练默认关闭 thinking：每条数据带 `chat_template_kwargs={"enable_thinking": False}`。

### 4.5 评估

```bash
PYTHONPATH=src python -m skill_classifier.training.evaluate \
  --base-model Qwen/Qwen3-0.6B \
  --adapter outputs/dpo_qwen3_0.6b \
  --test-file data/sft/test.sample.jsonl \
  --output outputs/eval_report.json
```

报告包含准确率、Macro-F1、每类 P/R/F1、混淆矩阵和错误样本。

### 4.6 启动推理服务

```bash
PYTHONPATH=src uvicorn skill_classifier.service.app:app --host 0.0.0.0 --port 8003
```

```bash
curl -X POST http://127.0.0.1:8003/internal/v1/skill/predict \
  -H "Content-Type: application/json" \
  -H "X-Internal-Service-Token: customer-internal-token" \
  -d '{"text":"我的快递到哪了","conversation_id":"conv_001"}'
```

响应：
```json
{"skill_code":"logistics_service","confidence":0.98,"model_version":"skill-clf-v0.1","latency_ms":18,"raw_text":"logistics_service"}
```

## 5. 接入 ai_service

见 `integration/ai_service_patch.md`。核心改动：

1. 复制 `integration/skill_arbiter.py` 到 `ai_service/ai_project/agent/harness/validator/`。
2. `Settings` 增加小模型服务地址、超时、内部令牌、置信度阈值、降级开关。
3. `jev.py` 的 `check_input` 返回 Jev 置信度。
4. `executor.py` 调用 `SkillArbiter.decide`，把两边技能码和裁决说明注入大模型。
5. `context.py` 的 `build_messages` 增加 `arbitration_note` 参数。

## 6. 部署

```bash
cd skill_classifier
docker compose -f deploy/docker-compose.yaml up --build
```

模型文件不打进镜像：把 `outputs/` 挂载到容器，或提前下载到镜像/共享卷。0.6B 可在 CPU 运行；GPU 场景可换 vLLM 后端进一步降延迟。

## 7. 实验结果

详细报告见 [`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md)。

### 7.1 独立测试集（298 条）

| 模型 | Accuracy | Macro-F1 |
|---|---:|---:|
| SFT（生产推荐） | **98.32%** | **98.33%** |
| DPO（对照实验） | 97.65% | 97.67% |
| JevK5 单独 | 93.96% | - |

### 7.2 JevK5 + 小模型路由对比

| 指标 | 数值 |
|---|---:|
| 一致率 | 92.95%（277 条） |
| 一致分支准确率 | 99.64% |
| 双错率 | 0.36%（1 条） |
| 不一致率 | 7.05%（21 条） |
| 不一致时小模型 / JevK5 | 80.95% / 19.05% |
| 小模型 5 个错误中置信度 >0.96 | 4 条 |
| 其中属于 JevK5 分歧 | 4 条 |
| LLM 裁决 oracle 上限（两候选） | 99.66% |

**生产建议：**

- 小模型使用 **SFT 适配器**；DPO 保留为对照实验。
- 默认规则：**不一致 → 大模型**；一致且 min(置信度) >= 0.85 → 共同技能码；一致但低置信 → 大模型。
- **不要用“小模型高置信”直接覆盖 JevK5 的分歧**：小模型 5 个错误里 4 个置信度 >0.96，且这 4 个全部是 JevK5 分歧样本。
- `local_primary=True`（小模型 conf >=0.9 直接采用）是可选低成本模式：LLM 调用从约 22 条降到 2 条，但 oracle 从 99.66% 降到 98.66%。
- 预加载技能时保留 `load_skill` 和切换提示，避免硬限制工具范围。

## 8. 当前状态

- [x] 标签、提示词、数据契约
- [x] SFT/DPO 样本生成器与样本数据
- [x] 训练/评估/推理/服务代码
- [x] 裁决模块与接入方案
- [x] 样本数据人工验收
- [x] 扩量到 SFT 4,002 / DPO 1,500，并通过泄漏与分布校验
- [x] 在 RTX 5090 上完成 SFT / DPO 训练
- [x] 独立测试集评估与 JevK5 路由对比
- [x] 小模型置信度分析与 5 条错误归因
- [x] 面试报告 `docs/EXPERIMENT_REPORT.md`
- [ ] 真实数据 holdout 与阈值校准
- [ ] 大模型在 21 条不一致 + 1 条双错上的真实裁决实验
