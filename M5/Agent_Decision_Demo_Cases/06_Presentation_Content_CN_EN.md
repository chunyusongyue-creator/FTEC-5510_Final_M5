# Agent Evidence Demonstration — Presentation Notes

**Supplementary Demonstration Cases — Not Part of Official Evaluation**

## Case A — FRAUD selection

Case A uses 984,300 HKD with ML p=0.9297 and score 100. Tools returned 5 structured observations. Opt2 sent the compressed evidence to the LLM; the model verdict was supports_decline. Python checked cited IDs and returned supports_decline. Final advisory: FRAUD.

- Initial Risk: p=0.9297, score=100, route=REVIEW_AGENT
- Additional Evidence: 5 tool observations; 12 cited IDs
- Evidence Processing: raw → structured → Opt2 pack → final context
- Agent Assessment: supports_decline
- Validation Result: supports_decline (downgraded=False)
- Final Recommendation: FRAUD

## Case B — NORMAL selection

Case B uses 2,925 HKD with ML p=0.7297 and score 30. Tools returned 5 structured observations. Opt2 sent the compressed evidence to the LLM; the model verdict was supports_pass. Python checked cited IDs and returned inconclusive. Final advisory: UNCERTAIN.

- Initial Risk: p=0.7297, score=30, route=REVIEW_AGENT
- Additional Evidence: 5 tool observations; 12 cited IDs
- Evidence Processing: raw → structured → Opt2 pack → final context
- Agent Assessment: supports_pass
- Validation Result: inconclusive (downgraded=True)
- Final Recommendation: UNCERTAIN

## Case C — UNCERTAIN selection

Case C uses 434 HKD with ML p=0.8309 and score 30. Tools returned 5 structured observations. Opt2 sent the compressed evidence to the LLM; the model verdict was supports_pass. Python checked cited IDs and returned inconclusive. Final advisory: UNCERTAIN.

- Initial Risk: p=0.8309, score=30, route=REVIEW_AGENT
- Additional Evidence: 5 tool observations; 9 cited IDs
- Evidence Processing: raw → structured → Opt2 pack → final context
- Agent Assessment: supports_pass
- Validation Result: inconclusive (downgraded=True)
- Final Recommendation: UNCERTAIN

## 45–60 second script (EN)

This slide is not an accuracy test. It shows how the frozen V1 Opt2 Agent receives a transaction context, calls five read-only tools, converts each return into structured evidence, compresses that evidence with Opt2, and sends the resulting state to the LLM. The model can only cite evidence IDs that exist in the tool records. Python then checks those IDs and may downgrade a PASS conclusion. The final output is an advisory human-review recommendation, not a payment authorization. Ground truth is shown only offline.

## 中文对照（约45–60秒）

这一页不是准确率实验。它展示冻结版 V1 Opt2 Agent 如何接收交易上下文、调用五个只读工具、把工具返回结果转换为结构化证据、再用 Opt2 压缩并送入 LLM。模型只能引用实际存在的证据 ID；随后 Python 校验这些 ID，并可能将 PASS 结论降级。最终输出只是人工审核建议，不是支付授权。Ground Truth 仅在离线评价区展示。
