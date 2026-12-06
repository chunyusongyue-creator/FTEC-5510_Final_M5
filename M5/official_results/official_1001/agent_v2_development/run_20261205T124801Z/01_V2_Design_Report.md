# V2 Evidence Fusion Agent 设计

- 版本身份：agent=v2；prompt=`prompts/v2_evidence_fusion.txt`；配置指纹含该 prompt 的 SHA256。
- 缓存命名空间：`D<n>_v2_score_results/`，与 `D<n>_opt2_v1_score_results/` 完全分离。
- 判断机制：四层输入（ML 先验 / 金融评分 / MCP 观察 / 未知）分工；禁止同源重复计数；
  NORMAL 与 FRAUD 对称要求正向证据；冲突必须显式说明；无法解决用 inconclusive。
- 审计字段：`risk_conflict_detected`、`risk_conflict_resolved`、`supporting_fraud_evidence`、
  `supporting_normal_evidence`（仅记录，不改变 verdict）。
- 安全边界：沿用原五个工具、5 工具上限、3 轮上限、原证据门禁、opt2 压缩、原解码参数。

## 风险

- 现有 `max_tokens=1600` 对"需解释冲突"的输出可能偏紧；本阶段不改参数，若出现截断应先缩短结构化输出。