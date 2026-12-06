# Agent Architecture and Workflow

## 1. 正式链路

```
Transaction
→ ML screening / financial rule scoring
→ PASS | REVIEW_HUMAN | REVIEW_AGENT
→ Frozen V1 Legacy Opt2 Agent (5 E1 tools)
→ Structured evidence + Opt2 context
→ LLM structured assessment
→ Python evidence/strategy checks
→ Structured Safety Verdict
→ Research Reference Label
→ Human review advisory
→ Simulated human/AI feedback
→ G1/G2/G3 R1/R2 continual learning
```

## 2. 组成

- **ML/规则**：D-model (116 features) 输出 `p_b`；金融规则输出 `total_score`、`route`、`mandatory`。PASS=不可疑；REVIEW_HUMAN=强制人工；REVIEW_AGENT=灰区Agent调查候选。
- **Agent**：`M5/m5_agent.py` `InvestigationAgent.investigate()`；最多5个工具、最多5次LLM调用（V1 spec），实际3笔均为2次LLM调用、5个工具。
- **Prompt**：`M5/m5_llm.py` `SYSTEM_PROMPT` + `M5/grayzone_learning/prompts/v1_legacy_2026-12-05.txt`；配置 `M5/grayzone_learning/configs/gz_config.json`；model `deepseek-flash`，temperature 0.0，top_p 1.0，max_tokens 1600。
- **工具**：`M5/m5_tools.py` + `M5/m5_mcp_client.py`；recent_transactions、beneficiary_history、device_history、velocity、amount_deviation。
- **证据**：`m5_mcp_client.make_handlers()` 返回MCP payload；`ToolObservation.to_prompt()` 形成 observations/evidence。
- **Python校验**：`M5/m5_agent.py` `_final()` 生成 structured verdict；`M5/grayzone_learning/runner.py` `reference()` 生成 reference label。
- **G2使用**：`M5/bank_continual_learning_v2/feedback.py` `agent_labels()` 读取 `reference_label`；`grey_feedback()` 形成 `assisted` 标签。

## 3. 两种输出

| 输出 | 代码 | 含义 |
|---|---|---|
| Raw LLM Verdict | `_final()` 的 `model_verdict` | LLM原始倾向：supports_pass / supports_decline / inconclusive |
| Structured Safety Verdict | `_final()` 的 `verdict` | 严格证据策略后的结构化安全判断 |
| Research Reference Label | `reference()` | 用于正式M5/G2的参考标签：NORMAL/FRAUD/UNCERTAIN |
| raw_label | `investigate.py` 的 `verdict_label(model_verdict)` | 正式JSON保存的映射后raw标签 |
| reference_label | `investigate.py` 的 `reference(ans)` | 正式JSON保存的最终参考标签 |

## 4. 关键限制

- G3是灰区Oracle参考组，不是对所有交易直接使用Ground Truth；PASS与强制人工反馈机制与其他持续学习组对应，不能把G3描述为全部标签正确。
- 正式1191笔JSON只保存`reference_label`、`raw_label`、调用数、token、latency、tool_trace等；没有保存`verdict`、`verdict_override_reason`、`inconclusive_reason`、`cited_evidence_ids`、`evidence_sufficient`。
- 因此无法恢复全部历史Structured Safety Verdict及降级数量；不能将54.41%/71.84%描述为严格Safety Verdict口径。
- Legacy V1 Opt2没有调用独立`v1_stats`行为统计汇总模块；`behavior_statistics = NOT_IN_ORIGINAL_CONTEXT`。
- 三笔案例是补充演示，不是正式1191笔的一部分，也不用于计算总体准确率。
