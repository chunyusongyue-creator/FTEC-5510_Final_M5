# Agent Technical Documentation

**状态：Current reference; frozen-code documentation.**
本目录用于答辩、面试、工程复盘；不包含新实验，不修改正式Agent/ML/持续学习代码。

## 文档

1. `01_Agent_Architecture_and_Workflow_CN.md` — 架构及数据流。
2. `02_Tool_Calling_and_Evidence_Processing_CN.md` — 五工具、observations/evidence、Opt2。
3. `03_Prompt_and_Context_Engineering_CN.md` — V0/V1 Legacy/V1 Opt2/V2及context。
4. `04_LLM_Decision_and_Python_Validation_CN.md` — model/structured/reference及Python门禁。
5. `05_Dual_Output_Human_AI_Collaboration_CN.md` — 双输出及G2实际使用reference_label。
6. `06_Three_Real_Cases/` — 三笔案例详细分析、Excel、完整ZIP。
7. `07_Financial_Risk_Scenario_Analysis_CN.md` — S1–S8正式定义、FP/FN、工具边界。
8. `08_Agent_Development_and_Optimization_CN.md` — V0/V1/V2开发状态及正式选择。
9. `09_Code_Responsibility_and_Data_Flow_CN.md` — 代码职责及数据流。
10. `10_Limitations_and_Future_Work_CN.md` — 限制与未来工作。
11. `11_Presentation_Key_Points_CN_EN.md` — 两页Presentation内容。

## 关键口径

- 正式Agent：Frozen V1 Legacy Opt2；1191笔（D1 588 + D2 603）。
- 正式Agent准确率：Reference Label Accuracy 54.41%/71.84%，不是严格Safety Verdict口径。
- 三笔案例：Supplementary Demonstration Cases，不计入正式准确率。
- `behavior_statistics = NOT_IN_ORIGINAL_CONTEXT`。
- G2读取`reference_label`，不读取structured verdict。
- 双输出是代码机制；真实员工双输出审核实验未做。
