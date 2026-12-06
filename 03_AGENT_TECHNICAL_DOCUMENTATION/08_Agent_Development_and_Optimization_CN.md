# Agent Development and Optimization (CN)

## 版本

| 版本 | 作用 | 当前状态 |
|---|---|---|
| V0 | 初始Agent/开发基线 | Historical/Development |
| V1 Legacy | 正式V1 policy layer | 正式1191笔的一部分 |
| V1 Opt2 | Legacy + Opt2上下文压缩 | **正式1191笔使用** |
| V2 Evidence Fusion | 证据融合研究 | Development/Not used in formal 1191 |

## 正式选择

- 正式Agent：`Frozen V1 Legacy Opt2`。
- 配置hash：`9cda27d457fef7eb8b0a8f1bce52d685021c8c1b04b2ca6af7ea5e3f32eef93c`。
- 正式D1 588、D2 603，共1191；tool calls 5,955；model calls 2,383。
- 正式Agent统计：correct 648、wrong 254、UNCERTAIN 229、FAILED 60；Reference Label Accuracy 54.41%，conditional 71.84%。
- 这些数字不是严格Safety Verdict口径。

## 为什么保留Legacy V1 Opt2

正式交付以已冻结并完成验证的V1 Legacy Opt2为准；V2 Evidence Fusion属于后续研究，不进入正式1191笔，也不应被描述为当前正式策略。Prompt/context优化记录和失败实验允许保留，但必须标为Development/Historical，不能混入正式指标。

## 上下文工程

- Opt2：observations压缩与score context去重。
- 不调用独立v1_stats；`behavior_statistics = NOT_IN_ORIGINAL_CONTEXT`。
- 三笔补充案例使用同一冻结配置；6次API请求、40,527 tokens、15次工具调用，独立于正式1191。

## 限制

- 没有保存正式structured verdict/override/cited IDs；无法做严格Safety Verdict完整评价。
- V2、V1变体及Prompt实验的结果只能作为开发证据，不是正式生产策略。
- 真实LLM输出可能漂移；三笔案例不代表正式总体准确率。
