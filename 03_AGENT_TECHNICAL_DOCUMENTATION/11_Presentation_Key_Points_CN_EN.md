# Presentation Content — Agent Evidence Processing & Three Cases

**Supplementary Demonstration Cases — Not Part of Official Evaluation.**

## Slide A — Agent Evidence Processing (English, 16:9)

Title: **From Transaction Context to Dual-output Advisory**

Flow:
`Transaction Context → Five Investigation Tools → Structured Evidence → Opt2 Compression & Context Deduplication → LLM Assessment → Python Evidence Validation → Dual-output Advisory → Human Review`

Small caption:
- Frozen V1 Legacy Opt2; 5 E1 tools; no live API in this slide.
- `Structured Safety Verdict` and `Research Reference Label` are different outputs.
- Behavior statistics are **NOT_IN_ORIGINAL_CONTEXT**.
- AI advisory is not payment authorization.

## Slide B — Three Real Investigation Cases

| | Case A | Case B | Case C |
|---|---|---|---|
| Amount | 984,300 HKD | 2,924.65 HKD | 433.67 HKD |
| ML p | 0.929675 | 0.729749 | 0.830868 |
| Key tool evidence | 240.58x median; 4/5 high-value payments; payee 0 history | 0.91x median; 0/1 low velocity; payee/device on file | 0.98x median; 1/3 low velocity; payee/device on file |
| Evidence refs | 12 | 12 | 9 |
| Raw LLM | supports_decline | supports_pass | supports_pass |
| Structured Safety | supports_decline | inconclusive | inconclusive |
| Research Reference | FRAUD | NORMAL | NORMAL |
| Human review | Required | Required | Required |

Caption: **Supplementary Demonstration Cases — Not Part of Official Evaluation. No accuracy is computed from these three cases.**

## 80-word case summaries

**Case A:** A 984,300 HKD payment with p=0.929675 and score 100. Tools show 4 payments in 1h (3,937,200 HKD), 5 in 24h, amount 240.58x the customer median, and a payee on file with no prior payment. The LLM returned supports_decline, cited 12 real IDs, and Python accepted the structured decline. Reference: FRAUD. Human review is still required; this is not a payment authorization.

**Case B:** A 2,924.65 HKD payment with high ML risk (p=0.729749) but low velocity and normal amount (0.91x median). Payee and device are on file. The LLM returned supports_pass and cited 12 real IDs. Python downgraded it to inconclusive because exclusionary evidence was insufficient under the E1-only policy. Structured: UNCERTAIN; Reference: NORMAL. Human review remains required.

**Case C:** A 433.67 HKD payment with p=0.830868, amount 0.98x the customer median, low velocity, and payee/device on file. The LLM returned supports_pass and cited 9 real IDs. Python downgraded to inconclusive for insufficient verified exclusionary evidence. Historical Reference was UNCERTAIN; this run's Reference is NORMAL. The difference is recorded, not used to overwrite history. Human review remains required.

## 45–60 second script (EN)

This is not an accuracy test. It shows how the frozen V1 Opt2 Agent receives a transaction, calls five read-only tools, converts returns into structured evidence, compresses the context, and asks the LLM for a structured assessment. Python checks cited evidence IDs and safety conditions. The key point is dual output: the LLM may lean normal while the structured safety verdict remains uncertain, because E1 evidence cannot prove exclusion. G2 uses the research reference label, not the safety verdict. Human review remains mandatory.

## 中文对照（约45–60秒）

这不是准确率实验。它展示冻结版V1 Opt2 Agent如何接收交易、调用五个只读工具、把返回结果转换为结构化证据、压缩上下文，并让LLM给出结构化判断。Python随后校验证据ID和安全条件。关键是双输出：LLM可能倾向正常，但结构化安全判断仍为不确定，因为E1证据不足以证明排除欺诈。G2使用research reference label，而不是safety verdict。人工审核仍然是必须的。
