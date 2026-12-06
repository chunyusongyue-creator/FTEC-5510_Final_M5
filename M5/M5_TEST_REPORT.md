# Member 5 本轮独立验收记录

## 已通过的离线测试

- 新增 `test_m5.py`：**33/33**，覆盖 Fast Path、灰区 Agent 调查、规则/Shadow 决策门、工具权限、E2/E3 证据引用约束、超时/工具失败/无 API 降级、future leakage 防护、上游真实函数回调、M1/M3 CSV 合并、输出 manifest、预算规则与 HTTPS request JSON 契约的模拟测试。
- 原 ZIP `test_fusion.py`：**14/14**（原件未修改）。
- 新补 `test_decline_gate.py`：**13/13**（原 ZIP **未包含原版 M3 测试**，本文件是 M5 自建兼容边界测试，不能当作 M3 原始验收记录）。
- `python -m py_compile m5_*.py test_m5.py test_decline_gate.py`：成功。
- `python m5_run.py --demo --agent scripted --modes A,B,B+,C --out m5_runs/demo_full`：成功生成交易级 JSONL/CSV、metrics 和 manifest。
- `python m5_run.py --demo --agent scripted --modes C --matrix --out m5_runs/demo_matrix`：成功进行阈值、调查深度、工具消融及三类故障注入测试。

## 本次不能声称已通过的项目

- 未使用真实 M1 冻结 10k–50k 交易数据；原 ZIP 没有这些文件。
- 未使用真实 M3 已校准模型产物；`models.py` 是 LightGBM 工厂，不是训练完成的模型。
- 未实际调用付费 LLM API（没有用户的 API Key，也不应在代码包中包含密钥）。HTTP JSON 结构测试是 `unittest.mock` 模拟。
- 尚未从真实交易特征生成器 → 规则引擎 → 模型评分 → Agent 跑完整真实性能 benchmark；真实全链 E2E 需要组员现有函数的 `UpstreamChain` 注入。
- 原 M4 完整治理 policy 未提供；工具白名单和证据的详细业务规则在正式冻结前必须再次对齐。
- Demo 中的回收率、FPR、P95 和人工审核预算只用于**程序连通性测试**，不可当最终研究结果。

## 冻结配置要点（来自 M3 交接）

`T_low(B)=0.129458`，`T_low(B+/C)=0.126206`，`T_high=1.0`，`rule_threshold=30`；3 调查步骤、5 工具调用、agent 不允许 DECLINE、需 E2/E3 且排除证据才可 PASS；Escalation Rate 是灰区转 `REVIEW_HUMAN` 的比例。

**机器可读原始结果位于：** `m5_runs/demo_full/`；所有真实研究 run 均应新建输出路径并保存 `M5_RUN_MANIFEST.json`。
