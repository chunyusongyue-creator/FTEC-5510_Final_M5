# Member 3 v2 模型优化包交接说明

文档日期：2026-12-03。接收对象：模型集成与报告成员。交付目录：`M3_v2_DELIVERY/`。

本文说明独立模型优化包的接口、运行和验收。既有 `5510 final/` 与原 M3 v2 实验目录保留原样；本包采用新版模型和实验阈值，单独命名与记录结果。配套范围说明见 `MODEL_SCOPE.md`。

## 1. 接收人先做什么

1. 在有配套依赖的 Python 环境中进入交付目录。
2. 运行 `python delivery.py check`，核对文件指纹、无标签推理、路由及随包 M5 适配验收。
3. 运行 `python delivery.py demo`，查看随包 Validation / 新验收 fixture 的离线示例。
4. 用自己的初始特征 CSV 运行 `python delivery.py predict --input <初始特征.csv> --output <新输出.csv>`。

```bash
cd M3_v2_DELIVERY
python delivery.py check
python delivery.py demo
python delivery.py predict --input fixtures/validation/inputs.csv --output my_predictions.csv
```

依赖安装、输出位置和检查的实际摘要以随包 `README.md`、`requirements.txt` 和命令输出为准。`check` 与 `demo` 用于离线复核，不会请求真实 LLM；正式交付时应附本次检查的实际输出，而不能把历史包的通过记录写成本包已通过。

## 2. 交付内容与用途

| 内容 | 用途 |
|---|---|
| 已选 `initial_context` 模型、校准器及配套编码/特征实现 | 对初始时点特征进行完整新版概率推理；编码映射与模型一起使用 |
| `delivery.py` | 统一检查、示例和无标签推理入口 |
| `thresholds.json` | 与新版模型配对的实验阈值、来源和版本；不覆盖旧正式阈值 |
| `probabilities/val_probs.csv` / `test_probs.csv` 兼容导出 | 供既有 M5 消费的逐笔校准概率；交易集合与来源必须明示 |
| `fixtures/validation/`、`fixtures/holdout/` | 各含 `inputs.csv`、`evaluation_labels.csv`、`rules.csv`、`probs.csv`、`expected_routes.csv`，支持离线复核 |
| 受控基础基线的独立概率与指标 | 同实验设计下的比较对象，不混入新版 `p_b` |
| 随包原样 M5 / Router 实现及兼容检查 | 不修改旧工程即可检查导入、路由与 A/B/C（Agent disabled）联调 |
| 实验封存、指标与哈希证据 | 支持选择来源、模型版本、数据来源和报告数字追溯 |

上述为交付文件职责。最终包清单和哈希记录是实际包含文件的依据；收到不完整文件时应补齐后再验收，不以本文替代实际产物。

## 3. 概率接口：必须兼容的字段

新版明确采用：**`p_b` 表示已选 `initial_context` v2 模型的校准概率**。这沿用旧 M5 的列名接口，但模型语义已升级，必须与新版 provenance 和阈值一起使用。**不伪造 `p_bplus`，不启用 B+ 路由**；受控基础基线单独提供，不能把它与旧冻结 B 或新版 `p_b` 混称为同一模型。

| 字段 | 类型与约束 | 接收方处理 |
|---|---|---|
| `transaction_id` | 非空字符串，单文件唯一 | 按 ID 关联，禁止按行号拼接；与对应 M1 数据/规则集合完全一致 |
| `p_b` | 有限浮点数，0–1，已经校准 | 作为本包 B/C 的新版 ML 概率；禁止使用原始分数代替 |
| `total_score` | 与对应初始规则结果一致的整数 | 旧适配器会逐笔与 M1 `total_score` / `rule_score` 比较 |
| `missing_key_fields` | 可解析布尔值，建议 `True` / `False` | 必须存在；保留新版导出的路由语义，不能由接收方自行置零 |
| `rule_action` | 对应初始规则动作，例如 `PASS` / `REVIEW` | 若提供，必须与 M1 初始规则动作一致 |
| `p_b_raw` | 可选，原始模型分数 | 只供校准诊断，不与校准阈值比较 |

`p_bplus` / `p_bplus_raw` 在本包没有独立模型对应时应省略，不能复制 `p_b` 凑字段。当前原 M5 适配器允许缺少 `p_bplus`；B+ 模式应跳过。若接收方其他工具硬编码要求八列，需显式修正工具或约定空列的读取行为，不能制造不存在的模型结果。

### 3.1 阈值必须与新版概率绑定

本包 `thresholds.json` 应保留旧接口可读取的 `thresholds.B.t_low` / `thresholds.B.t_high`：

- 新版 `B.t_low = 0.1700167392413466`，来自原 Validation 中已选 `initial_context` 的冻结实验工作点。
- `B.t_high = 1.0`，沿用既有 Router 的自动拒绝关闭设置。
- 版本应明确写为 M3 v2 独立实验，而非 `M3-FREEZE-1`。
- 应记录阈值选择标准、Validation 来源、模型 SHA256、校准来源、fixture 来源、列语义和研究预算定义。
- 本阈值不是旧版 Validation q0.95 阈值，不能套用旧 `formula` 或旧冻结自检结论。

旧正式 B/B+ 阈值仍属于原冻结包，不能用旧阈值配新版 `p_b`。调用原 M5 CLI 时必须显式传 `--t-low-b 0.1700167392413466 --t-high 1.0`；仅提供概率 CSV 不会自动让旧 CLI 读取本包 `thresholds.json`。

### 3.2 `test_probs.csv` 的数据身份

本实验已完成的是 seed=20261203 的新合成验收（holdout），不是再次使用旧正式 Test。若为了旧接口兼容导出文件名 `test_probs.csv`，文件名中的 `test` 仅表示接收接口槽位：文档与 manifest 必须明确其实际来源为新 holdout，并记录交易 ID 集合和源文件哈希。旧正式 Test 的概率与本次 holdout 的概率不得混合或互相冒名。

## 4. 原 M5 如何接入

代码核对后，原工程实际可用入口是 `m5_adapters.assemble_m1_m3(...)`，由 `m5_run.py` 的 `_load(args)` 调用；未发现原工程名为 `load_transactions` 的函数。若本包提供 `load_transactions`，它应明确是新增的便利包装，内部调用随包原 M5 适配函数，而不是修改或虚构旧接口。

原适配器调用形状：

```python
from m5_adapters import assemble_m1_m3

records = assemble_m1_m3(
    m1_root,
    predictions_csv,
    split="validation",
    calibrated_provenance="M3-v2-initial-context-experiment",
)
```

原适配器要求对应布局同时含：`data/<split>/base_features.csv`、`context_features.csv`、`labels.csv` 和 `results/<split>/A_v1.2_initial_decisions.csv`。因此仅提供模型概率 CSV 不能假装已满足整套旧适配器。随包已提供独立兼容布局，检查直接调用原函数并核对数量和路由，不修改旧工程。

原适配器会拒绝以下情况：重复交易 ID；base/context/labels/rules/pred 的 ID 集合不完全一致；缺少 `p_b`、`missing_key_fields` 或 `history_txn_count`；规则分数/动作冲突；`history_txn_count < 20` 但 `missing_key_fields=False`。必须修复源版本或导出，不能绕开检查。

原适配器读取标签是为后续评价组装 `y_true`；模型推理入口不得读取 `evaluation_labels.csv`。Agent/工具输入仍应排除标签。无标签推理、评价与联调要使用各自明确入口。

## 5. 初始信息与输出含义

增强模型读取初始 `base_features` 视图内原本可得的上下文，加工程特征与调参。没有把补充 `context_features` 中晚到的客户回应提前输入模型；不得把该模型称作“先看到未来客户回答的 B+”。实时使用时，调用方也必须提供同定义、同时间截面的特征，晚到回应保持缺失。

输出概率表示校准后的模型风险排序信号；完整动作仍由配套原 Router 决定。规则/缺失/冷启动/控制分支先处理；灰区再进入 Agent 候选。离线无 Agent 时，候选按既有失败回退转人工。`nonPASS recall` 表示进入复核的欺诈占比，不能写成自动拒绝率、确认欺诈率或真实 LLM 收益。

## 6. 报告可引用的实测结果

已选方案由 Validation 预选，随后在 6,000 笔新验收数据（176 笔欺诈）上评价。

| 指标 | 受控基础基线 | 已选 v2 增强方案 |
|---|---:|---:|
| AP | 0.4323 | 0.6649 |
| AUC | 0.8906 | 0.9644 |
| 完整 nonPASS recall | 81.25% | 82.95% |
| FPR | 9.00% | 8.64% |
| Agent 候选率 | 1.18% | 0.88% |
| Agent 不可用时总人工率 | 11.12% | 10.82% |

AP 差为 +0.2327；账户配对 bootstrap 1000 次的 95% 区间为 [+0.1702, +0.2971]。召回差为 +1.70 个百分点，区间为 [+0.00, +3.76] 个百分点，不能断言召回稳定提升。新验收阈值未重新按验收集分位数调整，因此验收召回不是严格等实际预算比较。

既有“规则基线 +1pp”口径在本实验 Validation 中不满足：规则率 9.37%，上限 10.37%，前置人工已达 10.92%。本实验用“完整前置人工率 +1pp”研究工作点，Validation 上限 11.92%。新验收总人工率 10.82%，原口径上限 9.80%，研究口径上限 10.93%。技术交付可以完成，但不得据此宣称原预算达标。

模型/校准/本地门控单笔实测 300 次的 p50/p95/p99 为 6.29/6.78/7.72 ms；排除历史聚合重建、网络、数据库和 LLM，不是支付全链延迟。

## 7. 交付验收清单

- [x] 完整包具备模型、编码/工程实现、校准器、依赖和实际文件清单。
- [x] `check` 实际完成，留存完整终端摘要与失败时的明确原因。
- [x] 无标签 `predict` 仅使用输入初始特征，缺失列/非法数值明确报错。
- [x] Validation / holdout 各 6,000 笔，ID、概率与对应规则结果一一对应。
- [x] `probabilities/val_probs.csv` / `test_probs.csv` 兼容字段和实际数据来源已声明。
- [x] 直接调用随包原 M5 适配器，B/C 使用 v2 `p_b` 与配套阈值，B+ 不被伪造。
- [x] Router 原样保留，逐笔路由与 `expected_routes.csv` 一致。
- [x] SHA256 与模型/数据/阈值来源可复核；未改原冻结工程。
- [x] 报告区分原预算、研究工作点和实际负荷，区分离线模型效果与 Agent 效果。

## 8. 核对依据

本说明依据只读检查下列原材料整理，历史 README 中“尚缺文件”等早期状态不覆盖实际已补齐的文件；M5 旧 README 中“C 用 B+”等描述以当前代码的 B/C 使用 `p_b` 实现为准。

- `5510 final/02_给M5_集成实现/README_给M5.md`：原交付内容与概率/审计要求。
- `5510 final/02_给M5_集成实现/模型与概率/README.md`：旧八列 CSV、阈值、冻结自检和模型编码要求。
- `5510 final/02_给M5_集成实现/对账_审核清单.md`：模型、校准、概率、复现脚本和正式产物的完整性契约。
- `5510 final/M5/m5_adapters.py`：实际 ID、字段、缺失/冷启动与规则一致性检查。
- `5510 final/M5/m5_run.py`、`m5_experiments.py`：实际入口、CLI 阈值参数、B/C 概率选择与缺少 B+ 时跳过行为。
- `5510 final/最终版/7_Member1_Final_Handoff/README.md`：初始/补充信息、禁止标签输入、最终规则、日志与报告范围。
- `M3_v2/results/frozen_selection.json`、`validation_metrics.json`、`holdout_metrics.json` 及中文实施报告：新版选定模型、实验阈值、实测指标与限制。
