# M5 最新续做入口（解压后先读）

## 已完成（全部真实实验已跑完，冻结已写入）
- 保留 M1/M2/M3 v2/M4/MCP 和原 M5 顶层源文件，未修改其中任何字节（346 条基线 0 改动；原 M5 顶层 23 文件 0 改动）。
- Dataset1 使用预定 seed=20261203，真实新版 M3 推理，6000 笔输入与冻结 fixtures 逐字段一致；路由和概率逐笔一致。
- 5351 PASS、596 强制人工、53 灰区（22欺诈、31正常）。仅53灰区执行 MCP 工具检查，265次实际本地查询全部成功。
- **冻结批次 `deepseek_official_r2`（deepseek-flash，并发调度）真实结果**：
  Dataset1（53 笔）：V0 71.70%（Recall 95.45%、FPR 41.94%）、**V1 81.13%（Recall 81.82%、FPR 9.68%、F1 83.72%）**、V2 73.58%（Recall 63.64%、FPR 3.23%）。
  Dataset2（独立 50 笔）：V0 58.00%（Recall 75.00%、FPR 35.29%）、**V1 78.00%（Recall 68.75%、FPR 5.88%、F1 75.86%）**；
  V1 vs V0 配对 McNemar **p = 0.021**；泛化差距 V0 −13.7pp、V1 −3.1pp。
- 冻结结果 `runs/freeze.json`：**best = v0**（预注册门控要求 Recall 不低于 V0，规则未放宽），
  **auxiliary = ["v1"]**——V1 作为"人工审核辅助候选"独立冻结（`runs/freeze_v1_advisor.json`），不绕过 M4 正式决策。
- 80% 目标：开发集 V1 达标（81.13%）；**独立集 V1 78.00%，未达标**。
- 三个批次严格隔离：`deepseek_official`（早期代码）、`api_codeduo_…`（不完整）、`deepseek_official_r2`（冻结批次）；
  任何指标只来自冻结批次，Excel 的 `Batch_Comparison` 逐一列出。
- Dataset2 已生成并执行：5292 PASS / 658 REVIEW_HUMAN / **50 灰区**（16 欺诈、34 正常），250 次 MCP 查询通过；
  标签在 V0 与 V1 全部预测完成后才解封（`data/dataset2/eval/labels_provenance.json`）。
- 测试：灰区 40/40、原 M5 66/66、M4 Fusion 14/14、门控 13/13；完整性 `clean: true`。
- **剩余未完成**：只有人工审核（两份模板全空，无 GT）。真实消耗累计 1555 次 LLM 调用 /
  8 749 575 prompt tokens / 716 207 completion tokens；费用 N/A。

## 最重要的文件
- `results/GrayZone_Full_Evaluation.xlsx`：两组灰区总审计表（53 + 50 笔，有GT，只给研究人员）。
  10 个 sheet：Summary、Dataset1_GrayZone、Dataset2_GrayZone、Rule_Score_Detail、Failure_Audit、
  Retest_Log、Agent_Version_Comparison、Error_Analysis、Human_Review_Comparison、Batch_Comparison。
- `results/Human_Only_Review.xlsx` 和 `results/AI_Assisted_Human_Review.xlsx`：无GT的同一批交易审核模板（dataset1/dataset2 两个 sheet），AI 组提供 V1 参考意见，人工回答当前全部 PENDING。
- `data/dataset1/summary.json`、`routes.csv`、`gray.jsonl`、`rules.jsonl`、`agent.jsonl`、`history.jsonl`、`hist.db`：真实离线产物。`eval/labels.csv` 独立评价标签。
- `runs/deepseek_official_r2/`：**冻结批次**（dataset1 v0/v1/v2、dataset2 v0/v1、`paired_final.json`、
  各版本 `metrics_primary/after_retest/valid_llm_only`）。
- `runs/freeze.json`：冻结记录（best/auxiliary/specs/hashes）；`runs/freeze_v1_advisor.json`：V1 辅助候选预注册；
  `runs/freeze_history/`：已撤回的旧冻结（保留证据）；`runs/_archive/`：被弃用的试跑（含原因）；
  `runs/api_codeduo_…`：CodeDuo 不完整批次（仅存档）。
- `docs/STATUS.md`：状态与真实指标。`docs/NEXT.md`：剩余步骤（人工审核）。

## Windows 使用方法
将压缩包解压到 `C:\\` 或 `D:\\` 等短路径，打开 `F5510` 根目录。不要解压至很深的文件夹。以下命令在根目录 PowerShell 执行：

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python -m pip install requests openpyxl pytest
# M3 的 numpy/pandas/lightgbm/sklearn 按其 requirements.txt 安装；如锁定版本无法安装，记录环境差异，不修改 M3。
python M5/grayzone_learning/integrity.py verify
python -m pytest -q -p no:cacheprovider M5/grayzone_learning/tests
```

使用自己拥有并授权的 API Key，在当前 PowerShell 会话设置：

```powershell
$env:M5_LLM_API_KEY='YOUR_KEY'
$env:M5_LLM_BASE_URL='https://api.deepseek.com'
$env:M5_LLM_MODEL='你的账号实际可调用的模型ID'
```
不要把真实密钥写进共享压缩包、代码、Git或聊天日志。也可以本地使用 M5/.env（不提交）；它是 M5 的合法本地新增文件。完整性检查若仅报告这个新增文件不代表外部冻结内容被改动。真实 API 执行会产生费用，请先确认预算。

```powershell
# Dataset1 与 Dataset2 均已生成，无需重新运行 prepare（dataset1）。
python M5/grayzone_learning/runner.py run dataset1 v0 --limit 5   # smoke（已在真实实验中做过）
python M5/grayzone_learning/runner.py run dataset1 v0             # 断点续跑
python M5/grayzone_learning/runner.py evaluate dataset1 v0
```
5笔 smoke 的真实结果可在配置和输入完全一致时直接续用；不能把只运行5笔当作全部53笔的成绩。先分析 V0 实际错误，再决定 V1/V2 提示词是否适用，必要时只改 M5 中对应尚未运行的候选提示词。候选运行后不要覆盖其结果；如需额外版本，要建立新的版本命名及隔离记录。

> **注意：V0/V1/V2 已在本次真实实验中全部跑完并冻结（best=v0）。**
> 现在直接 `run dataset1 …` 会被拒绝（防调参）。若要补测 V1 因余额丢失的 6 笔，见 `docs/NEXT.md` 第 1 节，
> 必须先移走 `runs/freeze.json`、记录理由、且只允许 `--retry-failed`。

```powershell
python M5/grayzone_learning/runner.py run dataset1 v1
python M5/grayzone_learning/runner.py evaluate dataset1 v1
python M5/grayzone_learning/runner.py run dataset1 v2
python M5/grayzone_learning/runner.py evaluate dataset1 v2
python M5/grayzone_learning/freeze_select.py v0 v1 v2   # 预注册门控 + "无候选合格则保留 V0"
```
如只验证 V0/V1，可传 `v0 v1`；必须包含全部已启动候选，不能遗漏不利结果。版本选择在不降低 V0 Recall、不增加 V0 FPR 的候选中比较整体参考准确率，再比覆盖率；80%仅目标。V0/V1/V2 共用 20 秒研究预算、3 步、5 工具、5 次 LLM 上限，原 M4 正式风控不变。V0 保留原 Prompt/Agent/Tools，仅新增统一网络请求上限（max_tokens 1600、temperature 0、top_p 1）用于公平研究对照，不能假称完全复现历史旧模型配置。

冻结后才执行（Dataset2 已生成，只需运行预测）：

```powershell
# python M5/grayzone_learning/prepare.py dataset2      # 已执行完毕
python M5/grayzone_learning/runner.py run dataset2 v0   # best=v0，因此这就是基准也是冻结版本
# 若 freeze.json 的 best 不是 v0，再跑一次对应版本；非冻结版本会被拒绝。
python M5/grayzone_learning/runner.py evaluate dataset2 v0
python M5/grayzone_learning/runner.py compare dataset2
python M5/grayzone_learning/export.py
```
第二组全部要求的预测完成后才开放评价标签。不得根据其结果优化并继续称为独立测试。

## 人工审核与反馈
在冻结Agent完成后重新执行 `export.py`。把两份无标签模板分别另存为 `results/review_h.xlsx` 和 `results/review_ai.xlsx` 后交给不同审核员，确保同一案例不会被同一人重复查看。两组均可看相同的 E1 历史资料；辅助组额外得到冻结Agent参考意见。记录真实人类标签及审核者，不给参与者总审计表。

```powershell
python M5/grayzone_learning/review.py import dataset2 M5/grayzone_learning/results/review_h.xlsx M5/grayzone_learning/results/review_ai.xlsx
python M5/grayzone_learning/review.py sample dataset2 50
```
输出 `results/reviews/dataset2/` 的实际人工指标与反馈样本。未收到人工回答时不可执行正式比较。反馈数据仅准备接口，不训练或修改M3。选择25/50/100%，两组相同交易ID且排除任一组UNCERTAIN；不按GT挑选正确案例。
