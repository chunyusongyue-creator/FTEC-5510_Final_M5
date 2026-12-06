# Three Real Agent Investigation Cases — Detailed Analysis

**Supplementary Demonstration Cases — Not Part of Official Evaluation.**
三笔均使用Frozen V1 Legacy Opt2、5个E1工具；共6次LLM请求、15次工具调用、40,527 tokens。不得用三笔计算总体准确率。

## Case A — High-risk Fraud Reference

`v1p2-s20261212-e00071151`，D2，984,300 HKD；ML p=0.929675；score=100；route=REVIEW_AGENT。

**真实工具证据**
- velocity：1h 4笔/3,937,200 HKD；24h 5笔/3,942,524.66 HKD。
- amount_deviation：当前984,300 vs 历史中位数4,091.35，约240.58x；prior sample 50。
- beneficiary_history：收款方在册，但此前0笔付款；created_at `2026-06-26T02:37:00Z`。
- device_history：设备在册，历史10笔；first seen `2026-01-18T05:39:00Z`。
- recent_transactions：6条近期事件。

**Agent输出**
- 5个工具；引用12个真实证据ID；Raw `supports_decline`；Structured `supports_decline`；Reference `FRAUD`；Python未降级。

**分析（事实）**
- 大额偏离、短时高额活动、收款方无历史付款记录同时出现，构成强风险组合。
- 收款方在册只说明关系存在，不证明本次意图；设备在册也不能排除账户/设备被接管。
- 正常行为信息：设备有历史、收款方为在册关系；这些信息不能覆盖大额/短时异常。
- Python接受：证据ID合法，模型给出decline，无冲突/无需降级。

**Analyst Interpretation**
- 人工应核查大额资金来源、收款方真实用途、是否本人操作、是否受诱导，以及1h/24h资金活动是否与客户正常经营一致。以上为事后业务分析，不是Agent当时推理记录。

## Case B — Normal Reference with Safety Warning

`v1p2-s20261212-e00068021`，D2，2,924.65 HKD；ML p=0.729749；score=30；route=REVIEW_AGENT。

**真实工具证据**
- velocity：1h 0笔；24h 1笔/1,914.06 HKD。
- amount_deviation：2,924.65 vs 历史中位数3,211.68，约0.91x；sample 50。
- beneficiary_history：收款方在册，此前1笔付款；created `2025-11-12T00:00:00Z`。
- device_history：设备在册，历史10笔。
- recent_transactions：6条近期事件。

**Agent输出**
- 5个工具；引用12个真实证据ID；Raw `supports_pass`；Structured `inconclusive`；Reference `NORMAL`；Override `insufficient_verified_exclusionary_evidence`；Python降级。

**分析（事实）**
- ML概率较高，但金额接近历史中位数、1h无交易、24h仅1笔，收款方/设备均在册，工具证据整体偏正常。
- 正常行为信息仍不能完全排除欺诈：工具不能确认资金来源、交易目的、是否受胁迫/诱导，也不能验证收款方实际控制人。
- 证据ID全部合法仍被降级，因为支持pass需要E2/E3或充分exclusionary evidence；五工具均为E1，未满足严格放行条件。
- 双输出：Reference NORMAL表示AI参考意见；Structured UNCERTAIN表示安全证据不足；人工仍须审核。

**Analyst Interpretation**
- 在G2模拟中，reference_label=NORMAL会作为AI参考意见；若人工错误且Agent与GT一致，按beneficial adoption概率可能纠正；若人工正确且Agent错误，按harmful adoption概率可能误导。当前实验未模拟“人工看到Safety Warning后改变采纳”的行为。

## Case C — Uncertainty and Conservative Review

`v1p2-s20261211-e00071940`，D1，433.67 HKD；ML p=0.830868；score=30；route=REVIEW_AGENT。

**真实工具证据**
- velocity：1h 1笔/397.94 HKD；24h 3笔/1,281.15 HKD。
- amount_deviation：433.67 vs 历史中位数441.17，约0.98x；sample 50。
- beneficiary_history：收款方在册，此前1笔付款。
- device_history：设备在册，历史10笔。
- recent_transactions：6条近期事件。

**Agent输出**
- 5个工具；引用9个真实证据ID；历史Reference `UNCERTAIN`；本次Raw `supports_pass`；Structured `inconclusive`；本次Reference `NORMAL`；Override `insufficient_verified_exclusionary_evidence`；Python降级。

**分析（事实）**
- 小额交易仍可能有较高ML风险，说明ML风险不等同于欺诈结论。
- 金额、设备、收款方均偏正常，但工具不能证明交易目的、收款方控制人、是否受诱导；E1证据不足以满足严格pass条件。
- 历史Reference UNCERTAIN与本次Reference NORMAL不同；可能是LLM输出变化/上下文差异/模型非确定性，但正式记录没有原始reasoning，**无法确定内部原因**，不得推测。
- 不得用本次新增结果覆盖历史正式1191笔记录。

**Analyst Interpretation**
- 人工应关注客户是否本人操作、是否受诱导、收款方真实用途及资金来源；当前工具无法确认这些事实。新增判断只作为演示，不改变正式历史标签。

## 三案例对比

| 项目 | A | B | C |
|---|---|---|---|
| 金额 HKD | 984,300 | 2,924.65 | 433.67 |
| ML p | 0.929675 | 0.729749 | 0.830868 |
| Score | 100 | 30 | 30 |
| 关键证据 | 240.58x金额、1h/24h高额、0历史收款 | 0.91x、低频、在册关系/设备 | 0.98x、低频、在册关系/设备 |
| Raw | supports_decline | supports_pass | supports_pass |
| Structured | supports_decline | inconclusive | inconclusive |
| Reference | FRAUD | NORMAL | NORMAL |
| Python | 接受 | 降级 | 降级 |
| 人工审核 | 需要 | 需要（冻结路由） | 需要（冻结路由） |

所有分析均基于实际保存的请求、响应、工具返回和校验文件；Analyst Interpretation已单独标注。
