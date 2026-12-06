# FTEC5510 — Member 5 Agent Engineering / Integration / Experiment 交付包

> **第一条原则：组员原有 `router.py`、`models.py`、`test_fusion.py`、两份交接说明、旧 setup 脚本均原样保留。** M5 新文件以 `m5_` 开头，直接调用 `router.route()` 和 `router.fuse()`；不重新实现路由、训练/校准模型或修改金融业务 policy。
>
> **结果区分：** `--demo` 下所有统计、规则输入和“模型行为”均为人工合成/脚本模拟，仅证明软件接口与流程可运行，绝不可写入正式实验报告作为真实 A/B/B+/C 结果。

## 一、原始交接与责任范围

文件来源：`02_给M5_集成实现(2).zip`、六人任务拆解、中文版 Proposal。

| M5 职责 / WP | 本次交付 | 状态 |
|---|---|---|
| WP8 Selective Investigation Agent | `m5_agent.py` + `m5_llm.py` | 可运行。真实 LLM 需要配置 API |
| WP9 Investigation Tools | `m5_tools.py` | 5 类受限工具接口；可注入 M1 冻结证据查询 |
| WP11 Budget + Early Exit | `AgentConfig` / `InvestigationAgent` | 最多 3 调查轮、5 工具调用；预算、无新证据、提前退出 |
| WP13 Fail-Safe | `m5_pipeline.py` + 原 `router.fuse()` | Agent 失败走 `failed → REVIEW_HUMAN`，缺少校准数据 fail-closed |
| WP12/系统集成 | `m5_pipeline.py`、`m5_integration.py`、`m5_adapters.py` | 组员原函数与数据/预测 CSV 接入点 |
| WP15 Experiment Harness | `m5_run.py` + `m5_experiments.py` | A/B/B+/C，对照、阈值、深度、消融、故障注入 |
| WP16 Latency | `m5_pipeline.py` + `m5_experiments.py` | Router、Agent、LLM、Tool、Fusion、M5 E2E、P50/P95/P99、throughput |
| WP22 支持正式实验 | JSONL/CSV、metrics、manifest、预算校验 | **需要 M1/M3 正式产物**才可宣称正式完成 |
| QA | `test_m5.py`（33）、原 `test_fusion.py`（14）、补 `test_decline_gate.py`（13） | 本地离线通过 |

**不属于 M5 独自负责：** Synthetic Dataset、训练 LightGBM、概率校准、融资业务规则定义、最终金融解释/Dashboard，以及 M1/M3/M4 的冻结批准。M5 仅接入它们；绝不在这个包中伪造。

## 二、文件说明

| 文件 | 作用 |
|---|---|
| `m5_tools.py` | 工具白名单、证据来源、排除性证据核验、单次工具耗时 |
| `m5_llm.py` | 真正 OpenAI-compatible HTTPS LLM 请求（配置即可切换提供方），限制返回 JSON；不依赖 SDK |
| `m5_agent.py` | LLM 规划、工具选择、计数和 deadline、证据绑定、结构化 M4 §7.7 输出 |
| `m5_pipeline.py` | 输入强制校验→**原始 router.route**→选择性 Agent→**原始 router.fuse**→完整审计 trace |
| `m5_integration.py` | M1 特征 / M1 规则 / M3 ML+calibration **真实上游函数**依赖注入，完整 E2E 分段计时 |
| `m5_adapters.py` | 按 transaction ID 合并 M1 train/validation/test 数据、规则判定、M3 校准概率、调查快照 |
| `m5_experiments.py` | 指标、吞吐、延迟分位数、A/B/B+/C 结果和不可篡改哈希 manifest |
| `m5_run.py` | 运行单次比较或敏感性/深度/消融/故障矩阵 |
| `m5_demo.py` | **纯模拟 fixture 和 ScriptedPlanner**，只能用于 demo/test |
| `test_m5.py` | 33 条新增验收测试，不访问付费 LLM |
| `test_decline_gate.py` | 补充 13 条路由边界兼容测试；**不是** M3 原始文件（原 ZIP 缺失） |
| `m5_runs/demo_full/` | 小规模 demo 输出，**禁止作为实验效果宣称** |

### 不变的原有文件

`router.py`、`models.py`、`test_fusion.py`、`test_fusion_输出.txt`、`README_给M5.md`、`D5_路由规格_M3_to_M5.md`、`SETUP.md`、`setup_env.sh`、`requirements.txt`。

原 `SETUP.md` 引用了本次 ZIP **没有包含**的 `freeze_run.py` / `report_artifacts.py` / Member1 数据目录；因此原教程中的“一键复现正式冻结结果”不能仅凭这个 ZIP 执行。请等待对应组员交付，不能误判为 M5 代码故障。

## 三、立即运行（无需 API、无需安装依赖）

**Windows / PowerShell**

```powershell
cd "02_给M5_集成实现"
python --version
python -m unittest -v test_m5
python test_fusion.py
python test_decline_gate.py
python m5_run.py --demo --agent scripted --modes A,B,B+,C --out m5_runs/demo_full
python m5_run.py --demo --agent scripted --modes C --matrix --out m5_runs/demo_matrix
```

**macOS / Linux**

```bash
cd '02_给M5_集成实现'
python3 -m unittest -v test_m5
python3 test_fusion.py
python3 test_decline_gate.py
python3 m5_run.py --demo --agent scripted --modes A,B,B+,C --out m5_runs/demo_full
```

Python **3.10+**。M5 的接口和运行框架仅依赖 Python 标准库；**真正加载 M3 LightGBM 时**仍需要原交付 `requirements.txt` 和组员提供的模型/校准器。注意 M3 原始 `setup_env.sh` 主要针对 macOS/Linux，而这里的 M5 脚本可以在 Windows 直接运行。

### Demo 输出

```text
m5_runs/demo_full/
├── A/
├── B/
├── Bplus/
├── C/
│   ├── transactions.jsonl   # 每笔路由、工具、证据、失败、分段耗时
│   ├── transactions.csv
│   ├── metrics.json         # Recall/FPR/Precision/F1、P50/P95/P99、吞吐等
│   └── M5_RUN_MANIFEST.json # 源码哈希、配置和文件哈希
├── M5_HUMAN_BUDGET.json     # C 人工负荷 vs A +1.0 个百分点
└── M5_EXPERIMENT_SUMMARY.json
```

**注意：** Demo 只有 10 笔人工样本，某些 demo 配置的人工预算会 **FAIL**，这是合理的警报，不要把它调成 PASS 来制造漂亮数据。A 组来自现成判定，其真正推理延迟不可测，报表明确输出 `null`，没有伪装成 0 ms。

## 四、接入真实 LLM

三个环境变量缺一不可。示例仅展示环境变量名，端点、模型名、密钥以你们实际有权访问的服务为准：

```powershell
# PowerShell；仅当前 Terminal 有效。千万不要上传密钥。
$env:M5_LLM_API_KEY = "your_key"
$env:M5_LLM_BASE_URL = "https://your-compatible-provider.example/v1"
$env:M5_LLM_MODEL = "your-allowed-model-name"
```

```bash
export M5_LLM_API_KEY='your_key'
export M5_LLM_BASE_URL='https://your-compatible-provider.example/v1'
export M5_LLM_MODEL='your-allowed-model-name'
```

然后执行 `--agent real`（非 demo 的 Model C 必须用真实 LLM，才能研究 Agent 推理增益）。每次 LLM 请求为**真正 HTTPS Chat Completions**，无密钥自动关闭；网络失败 / JSON 格式错误 / 模型胡乱引用证据均返回 `failed`，由原 `router.fuse()` 转人工。

`m5_llm.py` 使用同步网络请求和请求 timeout，不会产生隐藏的 Python 后台线程。但 socket timeout 仍不能数学上保证整个系统级的硬实时 deadline；银行生产部署仍需网关、容器/进程级 timeout。项目原型会记录实际延迟并 fail-safe。

## 五、接入 Member 1 + Member 3 的真实数据（最关键）

需要以下冻结文件（**目前给到的 ZIP 没有它们**）：

```text
M1_ROOT/
  data/{validation,test}/base_features.csv
  data/{validation,test}/context_features.csv
  data/{validation,test}/labels.csv
  results/{validation,test}/A_v1.2_initial_decisions.csv
M3/calibrated_predictions.csv  # transaction_id, p_b, p_bplus（已校准）
M3/RUN_MANIFEST_...json        # 版本/校准来源
```

建议提前由 M1/M3 确认交易唯一键和正式列名；目前适配器支持 `transaction_id`、`txn_id`、`tx_id`、`id`。`labels.csv` **只用于算指标**，工具和 LLM 不会读取这个字段。

**先 validation 校准与敏感性，锁定配置，再在 test 测一次**：

```powershell
python m5_run.py --m1-root "D:\FTEC5510\7_Member1_Final_Handoff" `
  --m3-predictions "D:\FTEC5510\M3\calibrated_predictions.csv" `
  --calibration-provenance "M3-FREEZE-1" `
  --split validation --agent real --modes A,B,B+,C `
  --out m5_runs/validation_real
```

```powershell
# 仅在 validation 分析、冻结以后运行 test；不要再按 test 分数调整阈值。
python m5_run.py --m1-root "D:\FTEC5510\7_Member1_Final_Handoff" `
  --m3-predictions "D:\FTEC5510\M3\calibrated_predictions.csv" `
  --calibration-provenance "M3-FREEZE-1" `
  --split test --agent real --modes A,B,B+,C `
  --out m5_runs/test_frozen
```

**`p_b` 与 `p_bplus` 不能是原始 predict_proba：必须由 M3 给出经过校准的概率。** 如果其 CSV 列名不同，先由 M3 生成符合契约的映射文件；不要由 M5 猜哪列是概率。路由阈值来自 M3 文档：B=0.129458，B+/C=0.126206；`t_high=1.0`。

### Investigation Tool 的真实上下文

M1 的 `context_features.csv` 通常只是特征列，不等于带审计来源的原始证据。若直接导入，适配器会把这些特征当作**未核验 E1**，**不能凭它们释放灰区交易**。要实现真正的 PASS（E2/E3 + 已验证排除性证据），必须按 M4 治理策略提供冻结上下文文件：

```json
{"transaction_id":"TX-001","tools":{"beneficiary_history":{"source":"m1_history_snapshot","observed_at":"2026-10-01T10:00:00Z","verified":true,"strength":"E2","data":{"beneficiary_age_days":365},"exclusions":[{"type":"established_beneficiary","field":"beneficiary_age_days","value":365}]}}}
```

以上只是**字段形状示例**，不代表 M4 已批准“365 天 = 安全”的业务条件。正式类型、门槛、证据强度和 provenance 需要 Member 4 认可。即使工具输入写了 `verified=true`，仍需上游实际完成来源校验；M5 不会把无来源的特征自动晋升 E2/E3。

提供 `--snapshots path/to/snapshots.jsonl` 后，M5 会读取真实工具快照；如给出交易时间 `timestamp`，未来时间证据会被拒绝。

### 完整端到端（M1/M3 真正按请求执行）

如果要把特征、规则、LightGBM+Calibration 的耗时一并测算，而不只是读取预计算 `p`，需要在组员的主调用程序中接入：

```python
from router import RouterConfig
from m5_agent import InvestigationAgent, AgentConfig
from m5_llm import OpenAICompatiblePlanner
from m5_tools import ToolRegistry
from m5_integration import UpstreamChain
from m5_pipeline import DecisionPipeline

# 这些是必须由 M1 / M3 提供的真实可调用函数，非本代码包伪造：
# def m1_feature_fn(tx): ...
# def m1_rule_fn(tx_and_features): ...
# def m3_calibrated_score_fn(tx_features_rules): ...

upstream = UpstreamChain(
    feature_fn=m1_feature_fn,
    rule_fn=m1_rule_fn,
    calibrated_score_fn=m3_calibrated_score_fn,
)
agent = InvestigationAgent(OpenAICompatiblePlanner.from_env(), ToolRegistry(),
                           AgentConfig(max_steps=3, max_tool_calls=5,
                                       latency_budget_ms=8000))
pipeline = DecisionPipeline(RouterConfig(t_low=0.126206, t_high=1.0),
                            agent, upstream_provider=upstream)
output = pipeline.process({'transaction_id': 'TX-001', 'evidence_context': real_context})
print(output.decision.as_row())
print(output.trace)  # latency_scope=FULL_FEATURE_RULE_ML_ROUTER_AGENT_FUSION
```

如果没有 `upstream_provider`，`e2e_latency_ms` 是**从已算好的风险分数开始到最终决策**；`latency_scope` 会明确写 `M5_FROM_PRECOMPUTED_CALIBRATED_SCORE_ONLY`，正式报告不可称之为“整个金融基础设施端到端延迟”。

## 六、治理与严格边界

1. `router.py` **唯一**决定先规则/缺失/Shadow，再灰区再 Fast Path；M5 不复制该判断。
2. `T_high=1.0`；高风险自动 DECLINE **未启用**。`approved_controls=()` 默认空，候选控制只进 Shadow 人工。
3. Agent 调查步骤 ≤3，工具调用 ≤5，连续两次无新增信息/已出现 E3/P1 可提前退出。
4. 仅允许 `recent_transactions`、`beneficiary_history`、`device_history`、`velocity`、`amount_deviation` 五类白名单工具；`time_context` 和 `cross_border_context` 需 M4 正式授权扩充接口后才能增加工具。
5. Agent 输出 `verdict / strength / evidence[] / exclusion_evidence[] / confidence / steps_used / tool_calls / early_exit_reason / missing_fields[]`。
6. LLM 引用的证据 ID 必须存在于真实工具观测；证据来源的 `verified` 和强度不是 LLM 自己声称的。`confidence` **不参与**付款放行。
7. `supports_pass` **必须**引用 verified E2/E3 且可追溯的排除证据，否则仍是 `REVIEW_HUMAN`。
8. `supports_decline` **只能**交人工，Agent 不能自动 DECLINE。
9. LLM/Tool 错误 -> `failed` -> 调原 `fuse()` -> `REVIEW_HUMAN`；输入损坏/概率未声明校准亦 fail-closed。
10. 禁止读取 label 或 `scenario_source` 作 Agent 推理；完整评估可在推理后将 label 加入 trace 计算 Recall/FPR。
11. M4 详细 §7.2/§7.5 全文**未在附件中**，当前实现依据 M3 的 D5 接口摘要；正式冻结前需要 M4 对证据级别和工具白名单做签字/确认。

## 七、实验与结果检查

- **Model A**：消费 M1 规则基线的正式 `rule_based_decision`，没有提供就 `SKIP`；不重造业务规则。
- **Model B**：使用 M3 已校准 `p_b` + 固定路由，无 Agent。
- **Model B+**：使用 M3 已校准 `p_bplus`，无 Agent 推理。
- **Model C**：与 B+ 同一校准分数和路由，灰区才调用真实 LLM 调查，按 `fuse()` 融合。
- **比较**：Recall、FPR、Precision、F1、Review Rate、Invocation Rate、Fallback Rate、灰区 Escalation Rate、延迟分位数、吞吐量。
- **成本**：`--assumed-llm-call-cost-usd` 与 `--assumed-tool-call-cost-usd` 可选，若没提供则成本=`null`；若提供，也仅为明确假设下的估计，不是按真实 Token 计费账单。
- **人工预算**：如果同时提供 A 和 C，则检查 `C review rate ≤ A review rate + 1.0pp`；否则状态 `UNVERIFIED`。
- **矩阵**：`--matrix --split validation` 检查 t_low、调查深度、每类工具移除、tool failure、model unavailable、timeout；正式 test 不允许用这项调参数。
- **分析分工**：M5 提供 raw results，Member1 负责最终置信区间，Member6 负责 FP/FN 金融解释和运营分析。

## 八、当前没有完成、必须等待其他成员的事项（真实状态）

| 事项 | 阻塞原因 | 谁提供 |
|---|---|---|
| 正式 M1 10k–50k 数据 | 未在 ZIP 中 | Member1 |
| 冻结后的 LightGBM、calibration 与 M3 p_b / p_bplus | 未在 ZIP 中；`models.py` 只给了模型**工厂**，没有训练权重/预测 | Member3 |
| 受信任排除证据规则和真正 context 查询 | M4 全量 policy 未在 ZIP 中，M1 snapshot 未给 | Member4 + Member1 |
| 模型 A 原始推理耗时、真正全链 E2E/吞吐 | 不能靠读取已存在决策 CSV 得到 | Member1 / Member3 + M5 |
| 真正 A/B/B+/C、RQ1–RQ4 结论和 Cost | 依赖正式冻结数据、真实 API 运行、重复实验 | 全组，M5 负责原始测量 |
| 由 M3 冻结数据文件重跑原 `freeze_run.py` | 原 ZIP 缺少该文件及数据 | Member3 |

只要这些资料齐全，就可使用这里的适配器接入；当前所给资料不足以诚实地产出真实项目的效果分数。**此代码属于 M5 已实现的工程接口与模拟验收，不等于银行生产上线。**
