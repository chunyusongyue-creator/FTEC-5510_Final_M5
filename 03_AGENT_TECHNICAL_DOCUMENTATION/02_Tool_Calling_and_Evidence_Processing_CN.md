# Agent Evidence Processing and Decision Mechanism

本文件只描述实际执行的Frozen V1 Legacy Opt2路径；不把V2 Evidence Fusion、独立v1_stats或未来工作台当作正式1191笔输入。

## Stage 1 — Transaction Screening

- 金融规则：`M1/7_Member1_Final_Handoff/code/policy_v1.2/rules.py`；场景S1–S8、规则S1-R1…S8-R2、交互INT-01/02/03。
- 增强ML：`M5/bank_continual_learning_v2/bcl_v2.py` 的 `Trainer`/LightGBM；116个D特征；Platt校准；`t_low`在固定验证集确定。
- 路由：`p_b >= t_low` 且非mandatory → `REVIEW_AGENT`；mandatory → `REVIEW_HUMAN`；否则 `PASS`。
- 只有`REVIEW_AGENT`进入Agent调查；D3从未用于训练/校准/阈值选择。

## Stage 2 — Initial LLM Context

实际传入（`M5/m5_tools.py: public_transaction`）：
- transaction_id、amount、currency、timestamp、p、total_score、missing_key_fields、cold_start、evidence_context。
- score context（p_b、total_score、scene_scores、rule_hits、interaction_ids、missing_reasons、transaction）由 `m5_agent`/planner 注入。
- system prompt = `m5_llm.SYSTEM_PROMPT` + `v1_legacy_2026-12-05.txt`；user prompt = `json.dumps(state)`。
- 3笔实际配置：model `deepseek-flash`，temperature 0.0，top_p 1.0，max_tokens 1600；config hash `9cda27d4…`。

## Stage 3 — Tool Selection and Execution

正式五工具（`M5/m5_tools.py: DEFAULT_TOOLS`，`M5/m5_mcp_client.py: make_handlers`）：

| 工具 | 查询 | 典型风险信号 | 典型正常信号 | 局限 |
|---|---|---|---|---|
| recent_transactions | 同账户决策时点前事件 | 短时多次/大额/异常事件 | 稳定日常交易 | 仅同账户、同split快照 |
| beneficiary_history | 收款人记录及历史付款 | 新收款人、0历史、名称不匹配 | 在册、长期、稳定付款 | 不能证明交易意图 |
| device_history | 设备记录及认证事件 | 新设备、设备变更、历史短 | 常用设备、历史长 | 设备可被共享/接管 |
| velocity | 1h/24h笔数与金额 | 短时高频/高额 | 低频、接近日常 | 受快照窗口限制 |
| amount_deviation | 当前金额/历史中位数/上界 | 高倍数、接近限额、超画像 | 约1x中位数 | 不能解释资金来源/目的 |

三笔案例均调用5个工具；工具返回写入`tool_trace`，经`ToolObservation`形成结构化 evidence。Ground Truth不在工具参数或输入中。

## Stage 4 — Structured Evidence

- `m5_mcp_client.make_handlers()` 返回MCP payload；默认五工具统一标记 `source=M1_frozen_synthetic_history_SQLite_MCP`、`verified=False`、`strength=E1`。
- `m5_tools.ToolObservation.to_prompt()` 输出 `tool/data/evidence/exclusions/high_priority/missing`。
- Evidence ID形如 `tool.field`（如 `velocity.previous_1h_payment_count`），由 `m5_agent` 从observations构建 `evidence` 字典；`cited_evidence_ids`只能在已存在ID中选择。
- 三笔案例引用：A 12个、B 12个、C 9个；均无非法/虚构ID。

## Stage 5 — Context Engineering

- Legacy V1 prompt layer：`v1_legacy_2026-12-05.txt`。
- Opt2：`M5/d_final_feedback/token_opt.py: pack_observations`；`dedupe_score_context`。
- 实际最终请求中`observations`已压缩，`score_context`已去重；`state`还包含`transaction`、`available_tools`等。
- `behavior_statistics` **不在原始context**：Legacy V1 Opt2没有调用`v1_stats.summarize`。事后可用既有代码生成摘要，但必须标为post-hoc，不能冒充原始LLM输入。
- 工具本身返回的1h/24h计数、金额、金额偏离等仍属于正式证据。

## Stage 6 — LLM Evidence Assessment

- `M5/grayzone_learning/runner.py: Planner.decide` 发送 `/chat/completions`，记录model、temperature、top_p、max_tokens、messages。
- `m5_llm`要求结构化JSON；`_final()` 读取`model_verdict`、`cited_evidence_ids`、`cited_exclusion_ids`、`confidence`。
- 模型实际输出与Prompt要求必须区分；本文件不声称获得隐藏思维链。正式JSON没有保存自然语言判断理由，只有原始tool_trace和结构化字段（历史记录甚至没有cited IDs）。
- 三笔实际Raw LLM Verdict：A `supports_decline`；B/C `supports_pass`。

## Stage 7 — Python Evidence Gate

实际代码：`M5/m5_agent.py: InvestigationAgent._final()`；`M5/grayzone_learning/runner.py: reference()`。

- `verdict = model_verdict`。
- 无cited evidence → `inconclusive` / `decisive_without_cited_evidence`。
- `verification_conflict` → `inconclusive`。
- `supports_pass` 且 `source_strength < 2 or not ex_ids` → `inconclusive` / `insufficient_verified_exclusionary_evidence`。
- 未批准的E2/E3记录 → `inconclusive` / `unapproved_simulated_evidence`。
- `reference()` 只使用 `model_verdict`；对 `insufficient_verified_exclusionary_evidence` 允许保留raw label，因此产生“Structured UNCERTAIN / Reference NORMAL”。
- Evidence ID合法不等于语义判断正确；Python校验是确定性的证据/策略检查。

## Stage 8 — Dual-output Advisory

| 案例 | Raw LLM | Structured Safety | Reference | Override |
|---|---|---|---|---|
| A | supports_decline | supports_decline | FRAUD | None |
| B | supports_pass | inconclusive | NORMAL | insufficient_verified_exclusionary_evidence |
| C | supports_pass | inconclusive | NORMAL | insufficient_verified_exclusionary_evidence |

人工工作台可同时展示Raw/Structured/Reference；这是产品设计，不是正式1191笔已完成的真实员工双输出审核实验。

## Stage 9 — Human Review and Feedback

- 人工审核获得交易上下文、五项工具证据、Evidence IDs、Structured/Reference输出。
- G1：人工标签；G2：`feedback.py: agent_labels()` 读取`reference_label` → NORMAL=0/FRAUD=1；UNCERTAIN/FAILED不形成明确AI建议。
- G2 `grey_feedback()`：初始`assisted=human`；正确AI且人工错误时按A可能纠正；错误AI且人工正确时按B可能误导；之后经70%/10%模拟质量控制。
- 正式实验是模拟人机协作，不是真实银行员工研究；AI建议不是支付授权。

## 历史限制

正式1191笔JSON没有`verdict`、`verdict_override_reason`、`inconclusive_reason`、`cited_evidence_ids`、`evidence_sufficient`。因此无法恢复每笔Structured Safety Verdict或统计降级数量；54.41%/71.84%必须标注为Reference Label Accuracy。
