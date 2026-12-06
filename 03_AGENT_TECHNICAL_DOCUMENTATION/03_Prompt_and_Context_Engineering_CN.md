# Prompt and Context Engineering (CN)

## 正式策略

- **V0**：初始Agent策略/开发基线；不是最终正式策略。
- **V1 Legacy**：正式Agent policy layer，文件`M5/grayzone_learning/prompts/v1_legacy_2026-12-05.txt`；与`M5/m5_llm.py`的`SYSTEM_PROMPT`、`FINALIZATION_PROMPT`组合。
- **V1 Opt2**：在V1 Legacy基础上使用`M5/d_final_feedback/token_opt.py`的`pack_observations`和`dedupe_score_context`压缩上下文；正式1191笔使用该组合。
- **V2 Evidence Fusion**：研究/开发探索；**不是正式1191笔策略**。正式JSON中不能把V2描述为生产策略。

## Prompt要求与实际输出

- Prompt要求结构化JSON：`verdict`、`confidence`、`cited_evidence_ids`、`cited_exclusion_ids`等；模型可以调用五个工具或finish。
- `m5_agent._final()`只接受已存在的证据ID；无证据的明确结论会降级。
- Prompt要求不等于模型内部推理；本目录不声称获得隐藏思维链，正式JSON也没有保存自然语言理由。

## Context Engineering

- 初始state包含transaction、ML p、financial score、score_context、available_tools、tool_descriptions、stage、constraints等。
- `pack_observations`压缩observations；`dedupe_score_context`去除重复score context。
- 最终state由实际LLM请求文件保存；三笔案例在`10_Agent_Decision_Demo_Cases.zip`的`08_final_llm_context.json`。
- **behavior_statistics = NOT_IN_ORIGINAL_CONTEXT**：Legacy V1 Opt2没有调用`v1_stats.summarize()`；该函数只能作为事后分析。工具本身返回的1h/24h计数、金额偏离仍属于正式证据。

## Token/延迟

- 正式Agent 1191笔统计：总tokens 13,358,876；model calls 2,383；tool calls 5,955；mean latency 9,468.65 ms。
- 三笔补充案例：6次API请求、40,527 tokens、15次工具调用；不并入正式统计。
