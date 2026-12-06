# LLM Decision and Python Validation (CN)

## 字段链路

```text
plan['verdict'] → model_verdict
_final(): verdict = model_verdict
  → 证据/策略检查
  → structured verdict + verdict_override_reason
investigate.py:
  → raw_label = verdict_label(model_verdict)
  → reference_label = reference(ans)
```

正式JSON只保存`raw_label`/`reference_label`；没有保存`verdict`、`verdict_override_reason`、`inconclusive_reason`、`cited_evidence_ids`、`evidence_sufficient`。

## 实际校验（`M5/m5_agent.py: _final`）

- 无cited evidence：`inconclusive` / `decisive_without_cited_evidence`。
- verification conflict：`inconclusive`。
- `supports_pass`且`source_strength < 2 or not ex_ids`：`inconclusive` / `insufficient_verified_exclusionary_evidence`。
- 未批准的E2/E3：`inconclusive` / `unapproved_simulated_evidence`。
- `supports_decline`：若有cited IDs，结构化可接受。

## Reference映射（`M5/grayzone_learning/runner.py: reference`）

```python
raw = verdict_label(model_verdict)
if error or verification_conflict or no cited IDs or no evidence: return 'UNCERTAIN'
if override not in (None, 'insufficient_verified_exclusionary_evidence'): return 'UNCERTAIN'
return raw
```

关键：`reference()`使用`model_verdict`；`insufficient_verified_exclusionary_evidence`被允许保留raw。因此可能出现：

```text
Raw: supports_pass
Structured: inconclusive
Reference: NORMAL
```

## 三笔案例

- A：`supports_decline` → `supports_decline` → FRAUD；无降级。
- B/C：`supports_pass` → `inconclusive` → NORMAL；override=`insufficient_verified_exclusionary_evidence`。
- 所有cited IDs均存在；B/C降级是策略性的证据不足，不是ID伪造或技术失败。

## 限制

- Evidence ID合法 ≠ 语义正确。
- 正式54.41%/71.84%是Reference Label Accuracy，不是严格Safety Verdict准确率。
- 历史JSON无法恢复structured/override/cited IDs；不能统计历史降级数量。
