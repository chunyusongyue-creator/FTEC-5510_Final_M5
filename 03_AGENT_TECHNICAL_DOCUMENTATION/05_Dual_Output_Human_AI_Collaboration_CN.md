# Dual-output Human–AI Collaboration

**核验结论：双输出是代码实际产生的机制，不是展示层虚构。**
但“人工工作台同时展示双输出”仍是产品设计；正式1191笔没有完成真实员工双输出审核实验。

## 1. Structured Safety Verdict

- 代码：`M5/m5_agent.py` `InvestigationAgent._final()`（约360–428行）。
- 输入：`model_verdict`、证据ID、exclusion IDs、证据来源/强度、verification冲突。
- 输出：`verdict`（supports_pass/supports_decline/inconclusive）、`verdict_override_reason`、`inconclusive_reason`、`evidence_sufficient`、`cited_evidence_ids`。
- 作用：执行严格证据策略；证据不足/策略冲突时降级为inconclusive。

## 2. Research Reference Label

- 代码：`M5/grayzone_learning/runner.py` `reference()`（约204–210行）。
- `verdict_label(model_verdict)`：supports_pass→NORMAL；supports_decline→FRAUD；其他→UNCERTAIN。
- 有error/verification冲突/无cited IDs/无evidence → UNCERTAIN。
- 如果`verdict_override_reason`不在`(None, 'insufficient_verified_exclusionary_evidence')` → UNCERTAIN。
- 否则返回raw mapping。
- 该函数使用`model_verdict`而不是structured `verdict`。

## 3. 为什么出现 UNCERTAIN / NORMAL

以Case B/C为例：

```text
model_verdict = supports_pass
verdict = inconclusive
verdict_override_reason = insufficient_verified_exclusionary_evidence
reference_label = NORMAL
```

原因：`reference()`把`insufficient_verified_exclusionary_evidence`列为允许保留raw label的例外；因此结构化安全判断为UNCERTAIN时，reference仍可为NORMAL。

这表示：
- AI参考意见：倾向正常。
- 安全审查状态：证据不足，不能作为结构化放行。
- 人工路由：仍为REVIEW_AGENT，需要人工审核。

## 4. G2实际使用规则

`M5/bank_continual_learning_v2/feedback.py`：

- `agent_labels()`：读取`r['reference_label']`；NORMAL→('OK',0)，FRAUD→('OK',1)，UNCERTAIN/其他→('UNCERTAIN',None)，error→FAILED。
- `grey_feedback()`：`assisted=h`；仅在`st=='OK'`时，按A/B模拟采纳机制可能改变`assisted`。
- `build_round()`：G2灰区训练标签用`assisted`，不是structured verdict。

因此，对于Structured UNCERTAIN / Reference NORMAL：
- G2把NORMAL作为非约束性的AI参考意见；
- 初始人工标签仍为基础；
- AI建议只在正确/错误采纳概率条件下改变模拟标签；
- 最终标签还要经过70%/10%质量控制。

## 5. 历史限制

正式1191笔JSON只保存`reference_label`和`raw_label`，没有保存：
- structured verdict；
- override reason；
- inconclusive reason；
- cited evidence IDs；
- evidence sufficient状态。

因此无法恢复历史安全降级数量，也无法计算严格Safety Verdict口径的完整准确率。正式54.41%/71.84%是Reference Label Accuracy。
