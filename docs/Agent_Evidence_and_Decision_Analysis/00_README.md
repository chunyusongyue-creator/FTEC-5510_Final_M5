# 08 — Agent Evidence & Decision Analysis

**状态：Current reference folder / Supplementary Demonstration Cases。**
本目录不修改正式代码、正式1191笔Agent结果或390个ML结果。

## 内容

- `01_Agent_Architecture_and_Workflow.md` — Agent与ML/人工反馈的整体架构。
- `02_Agent_Evidence_Processing_and_Decision_Mechanism.md` — 从工具调用到双输出的9阶段机制。
- `03_Dual_Output_Human_AI_Collaboration.md` — Structured Safety Verdict 与 Research Reference Label。
- `04_Three_Real_Cases_Detailed_Analysis.md` — 三笔补充案例的真实数据及业务分析。
- `05_Financial_Risk_Scenario_Analysis.md` — S1–S8正式场景定义、FP/FN及工具边界。
- `06_Code_Trace_and_Data_Flow.md` — 代码职责、函数及数据流。
- `07_Research_Limitations_and_Future_Work.md` — 研究限制与后续工作。
- `08_Presentation_Content_CN_EN.md` — 两页Presentation讲稿与案例说明。
- `09_Three_Cases_Summary.xlsx` — 三笔案例汇总。
- `10_Agent_Decision_Demo_Cases.zip` — 完整原始记录及runner。

## 关键口径

- 正式Agent：Frozen V1 Legacy Opt2；正式调查1191笔（D1 588 + D2 603）。
- 三笔案例：`Supplementary Demonstration Cases — Not Part of Official Evaluation`。
- 正式Agent准确率54.41%、条件准确率71.84%均为 **Reference Label Accuracy**，不是严格Safety Verdict完整准确率。
- `behavior_statistics = NOT_IN_ORIGINAL_CONTEXT`：Legacy V1 Opt2没有调用独立v1_stats汇总模块。
- G2正式实验读取`reference_label`，不读取structured verdict；双输出工作台是产品设计，未做真实员工行为实验。
- Ground Truth/scenario_truth仅用于离线评价，不在Agent输入或LLM上下文中。
