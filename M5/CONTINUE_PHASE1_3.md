# FTEC5510 M5 Phase 1–3 断点续做（新版整合工程）
当前工作区根目录为 FTEC5510_Integrated。此前 Phase 1–3 已执行一部分，禁止重新从零开始。先读取本文件及 M5/history_legacy_model/ORIGINAL_PHASE1_3_PROMPT.txt；后者保留全部原任务和验收要求，本文件中的路径、版本、预算与续做规则优先。

## 1. 唯一正式路径与写入边界
M1：M1/7_Member1_Final_Handoff；M2：M2/shared_M1_policy（只读参考，权威规则在 M1）；M3：M3_v2_DELIVERY（M3-V2-INITIAL-1）；M4：M4/router.py 及 M5/router.py 冻结等价副本；MCP：MCP；开发：M5/grayzone_learning。旧 02_给M5_集成实现 已删除，禁止重新创建或调用。只允许在 M5 写入，M1/M2/M3/M4/MCP/根目录只读。禁止修改原 M5 V0 Agent 核心及正式 Router/Fusion。运行前设置 PYTHONDONTWRITEBYTECODE=1、pytest 缓存及临时目录定向 M5。使用现有 integrity.py verify 检查整理后已建立的基线，旧基线保留在历史目录，不用旧路径哈希误判。仅确有合法本地路径变化时记录理由并重新快照。验证 M3 manifest 与 M1 freeze；所有外部文件最终零变化。

## 2. 先检查真实断点，禁止重复消耗
已有 common.py、configs/gz_config.json、integrity.py、adapters/m1_source.py、scratch/llm_probe.py、scratch/llm_smoke.py，以及 Dataset1/m1（小写 data/dataset1/m1）生成数据和 manifest。种子 20261203、第二批预注册 20261204。第一批生成目录含 train/validation/test，正式 Agent 开发只取其中 test 的 6000 笔，不把另两组拿来训练或增加测试样本。整理时已通过 M1 freeze 18 项、Dataset1 manifest 19 项、M3 delivery.py check（70 哈希、两组6000推理及路由一致）、M4 14+13 条及 M5 66 条离线测试；详情见 M5/grayzone_learning/docs/REPACK_VALIDATION.md。新布局完整性基线已建立，先 verify，禁止无理由重置。先核对已生成数据每个文件 SHA-256、与 M3 holdout fixtures 的逐笔 ID/字段/评分对应；如一致直接复用，不覆盖。检查是否存在已有 LLM 逐笔输出、运行状态、测试日志；只有真实且版本、输入、数据库及配置哈希一致的结果才能断点续用。未发现结果不能宣称已跑完。输出 DONE/PARTIAL/PENDING/BLOCKED 清单并继续实施。

## 3. 完成 Phase 1
补齐 M3 v2 适配、完整路由、灰区导出、数据库匹配和离线测试。冻结 T_low/T_high 从交付读取；初始预期 5351 PASS、596 REVIEW_HUMAN、53 REVIEW_AGENT（22 fraud/31 normal），必须真实核对，不能硬编码。只允许 REVIEW_AGENT 进入 LLM，禁止强制审核/PASS。使用 M3 delivery.py/feature_runtime 的现有推理接口，p_b 是新版增强概率，不造 p_bplus；旧 M5 adapter 如果依赖旧接口，在新目录独立适配。MCP 构建器显式传入对应生成历史目录及 M5 内新数据库，检查 seed、ID、账户、时间、历史覆盖和只读/时点限制。原数据库不可写。M3 research 中硬编码旧路径时使用 M5 外部调用或隔离副本，不修改原件。复用 M1 规则实现，详细导出真实分项及 route reason，模型原因用真实贡献值（可得时），不编造。独立评价标签与 Agent 输入物理隔离，禁止 Agent/工具/审核员读取 GT、scenario truth、未来信息或隐藏生成标签。

## 4. 完成 Phase 2：真实 Agent 优化与测试
先运行保留 V0（5笔 smoke，再全部 Dataset1 灰区；如有有效 checkpoint 只补未完成样本）。历史 C1/C2 116笔约54% 是旧环境条件准确率，读取 M5/history_legacy_model/harness_runs，不当作新版基准。使用真实已配置 LLM，API Key 从环境或 M5/.env，禁止输出密钥、自动尝试无关服务商或将密钥发往不对应的端点。先核实模型及预算，再有限次优化 V1（Prompt/Planner）、V2（反证、证据验证）、必要时 V3（有限复核）；只有真实错误支持才新增功能。原 M4 正式调查预算和安全规则保持不变；若离线辅助审核需要更大预算，单列为 research-only，严禁改变正式路由或宣称可实时部署。预先冻结版本选择规则，目标 Overall Accuracy >=80%，同时报告 Recall/FPR/coverage/成本/延迟。UNCERTAIN、失败保留在总分母；条件准确率另报。开发集允许错误分析但不得写入逐笔答案或交易 ID 捷径。不得反复试随机种子、删除难例或为了达80%读标签。保存逐笔结果和运行配置，失败记录可续跑。冻结最佳版本及哈希后才处理第二批独立6000 test，按预注册 seed 20261204 生成或验证，禁止用第二批调 Prompt。第二批只运行 V0 和冻结最佳版本，预测封存后才读 GT；若低于80%如实报告，附置信区间和同样本配对比较。没有 API/正确数据库则 BLOCKED，不伪造结果。

## 5. 完成 Phase 3 与交付
生成 M5/grayzone_learning/results/GrayZone_Full_Evaluation.xlsx（全部两组灰区、不遗漏失败；Summary、Dataset1_GrayZone、Dataset2_GrayZone、Rule_Score_Detail、Agent_Version_Comparison、Error_Analysis、Human_Review_Comparison）。保存交易字段、M1/M2真实总分/分项/触发原因/来源、M3原始及校准概率/阈值/特征贡献可得时、M4为何未强审且入灰区、各 Agent 原始/验证/参考答案/证据/工具/耗时/成本/正式 Fusion、GT/正确性及人工标签。Excel 只供评价研究者，独立无标签 JSONL 供 Agent。另输出 Human_Only_Review.xlsx、AI_Assisted_Human_Review.xlsx；相同 ID 和底层信息权限，随机盲测，不含 GT。人工真实反馈缺失标记 PENDING，不用 LLM 假装人工。保存反馈接口（25/50/100%灰区、相同交易、独立人工标签），不在本次正式重训。遵守原 Prompt 全部测试和报告要求；迁移任何仍依赖旧模型的 M5 测试为 v2 等价测试，不复建旧模型或删弱化安全测试。运行 M4 独立融合测试可只读执行；新增测试及日志放 M5。

## 6. 最终汇报
明确哪些是此前完成、此次补齐、仍阻塞；两批路由数量、欺诈/正常数、V0与最佳版本的真实 Overall/Conditional Accuracy、Recall、FPR、coverage、延迟、成本、失败、逐笔结果及报告路径；人工实验状态；所有外部文件哈希不变；测试实际通过/失败数量。不得将历史、离线假模型或开发集指标冒充独立真实结果。按实际预算执行，保存断点。现在继续完成，而不是重新生成已存在的代码或仅输出计划。
