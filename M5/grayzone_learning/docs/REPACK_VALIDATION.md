# 整理版验证记录

- M3 delivery.py check：PASS，70 项清单哈希，Validation 和 Holdout 各 6000 笔，概率误差均小于 1e-12，路由及 B/C 离线一致性通过，7 项输入安全检查通过，LLM calls=0。
- M4 原融合验收：14/14；原控制门验收：13/13。
- M5 unittest（test_m5、test_agent_conclusion、test_decline_gate、test_sqlite_mcp、test_verification_evidence）：66/66。历史 agent_quality.py 中与旧模型无关的评价函数提取到 M5/agent_quality.py，保留原评价口径；MCP 混合集成测试改为新版验证概率，原安全断言未删除。
- M1 冻结检查：18 项；已生成 Dataset1 manifest：19 项哈希均通过，含 18000 Train、6000 Validation、6000 Test。此项仅验证本地生成数据内部完整性，仍需逐笔与 M3 Holdout 核对。
- M1/M2/M4/MCP 和 M3 保留文件均与原包字节一致；M3 .env 含凭据且不在模型清单中，未分发。未执行真实 LLM、未优化 Agent、未创建第二批或正式灰区工作簿。
