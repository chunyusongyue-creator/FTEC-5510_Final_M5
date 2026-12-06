# Code Trace and Data Flow

本文件中的行号来自冻结代码；未修改任何代码。三笔案例的完整`08_Code_Trace.md`、`08_Code_Trace.csv`在`10_Agent_Decision_Demo_Cases.zip`中。

| 能力 | 文件 | 函数/位置 | 输入 | 输出 |
|---|---|---|---|---|
| 初始交易白名单 | `M5/m5_tools.py` | `public_transaction()`（约222行） | pipeline row | transaction_id/amount/currency/timestamp/p/total_score等 |
| Agent初始化 | `M5/m5_agent.py` | `InvestigationAgent.__init__()`（约50行） | planner/registry/config | agent |
| 工具选择/LLM请求 | `M5/grayzone_learning/runner.py` | `Planner.decide()`（约143行） | state/timeout | tool/finish JSON；`/chat/completions` payload |
| Prompt | `M5/m5_llm.py` | `SYSTEM_PROMPT`、`FINALIZATION_PROMPT` | — | system message |
| V1 Legacy prompt | `M5/grayzone_learning/prompts/v1_legacy_2026-12-05.txt` | — | — | V1 policy layer |
| 工具执行 | `M5/m5_tools.py` | `ToolRegistry.run()`（约126行） | tool/context | `ToolObservation` |
| MCP工具实现 | `M5/m5_mcp_client.py` | `make_handlers()`（约218行） | DB/split | five handlers |
| 观测结构 | `M5/m5_tools.py` | `ToolObservation.to_prompt()`（约88行） | observation | tool/data/evidence/exclusions等 |
| Opt2压缩 | `M5/d_final_feedback/token_opt.py` | `pack_observations()`（约147行） | observations | compressed observations |
| Python结构化校验 | `M5/m5_agent.py` | `_final()`（约360–428行） | plan/evidence | structured verdict/override/cited IDs |
| Reference映射 | `M5/grayzone_learning/runner.py` | `verdict_label()`（203行）、`reference()`（204–210行） | model_verdict/override | NORMAL/FRAUD/UNCERTAIN |
| 正式记录写入 | `M5/d_final_feedback/investigate.py` | `run_one()`（约451–455行） | ans | reference_label/raw_label等14字段 |
| G2读取 | `M5/bank_continual_learning_v2/feedback.py` | `agent_labels()`（8–19行） | JSON | ('OK',0/1)或('UNCERTAIN',None) |
| G2模拟采纳 | `M5/bank_continual_learning_v2/feedback.py` | `grey_feedback()`（57–81行） | human/agent | assisted label |
| G2训练标签 | `M5/bank_continual_learning_v2/feedback.py` | `build_round()`（约107行） | route/assisted/human | training_label |
| 行为统计（仅post-hoc） | `M5/d_final_feedback/v1_stats.py` | `summarize()`（约56行） | observations/context | behavior summary；不在原始Legacy V1 context |

## 数据流

```
M1 policy/ML features
  → M3/M5 D-model p_b + total_score
  → route REVIEW_AGENT
  → public_transaction + score_context
  → five MCP E1 tools
  → ToolObservation (evidence IDs, source=E1, verified=False, strength=E1)
  → Opt2 pack_observations + dedupe_score_context
  → LLM structured JSON (model_verdict, cited_evidence_ids, cited_exclusion_ids)
  → _final() structured safety verdict
  → reference() research reference label
  → investigate.py JSON (reference_label + raw_label only)
  → G2 agent_labels() reads reference_label
  → grey_feedback() assisted label
  → build_round() training_label
```

## 关键事实

- `investigate.py`没有保存`ans['verdict']`、`verdict_override_reason`、`inconclusive_reason`、`cited_evidence_ids`、`evidence_sufficient`；历史1191笔无法恢复这些字段。
- `reference()`使用`model_verdict`，并对`insufficient_verified_exclusionary_evidence`保留raw label。
- `behavior_statistics`不在Legacy V1 Opt2原始context；`v1_stats.summarize()`只能作为事后分析。
