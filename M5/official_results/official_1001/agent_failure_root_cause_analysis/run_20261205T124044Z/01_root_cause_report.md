# Agent 欺诈误判根因分析（Old V1 Legacy + opt2）

- run_id official_1001；config_hash 9cda27d457fef7eb8b0a8f1bce52d685021c8c1b04b2ca6af7ea5e3f32eef93c；生成时间 20261205T124044Z

欺诈 291 笔：TP 100、FN 118、UNCERTAIN 52、技术失败 21；正常 900 笔。

## 主要归因（FN）

primary_cause secondary  count  share confidence
           R4        R5     97  0.822  Supported
           R6        R5     21  0.178  Supported

## 工具调用对比（部分）

               tool  fraud_FN_call_rate  fraud_TP_call_rate  fraud_UNC_call_rate
recent_transactions                 1.0                 1.0                  1.0
beneficiary_history                 1.0                 1.0                  1.0
     device_history                 1.0                 1.0                  1.0
           velocity                 1.0                 1.0                  1.0
   amount_deviation                 1.0                 1.0                  1.0

## 风险信号对比

     group   n  p_median  p_ge_0_5  score_median  score_ge_30  missing_pct  mean_tools
  fraud_FN 118    0.2838        31          30.0           86          0.0         5.0
  fraud_TP 100    0.7811        69          60.0           76          0.0         5.0
 fraud_UNC  52    0.2207        12          35.0           51          0.0         5.0
fraud_FAIL  21    0.8925        19          50.0           20          0.0         5.0
 normal_TN 548    0.0992         4          20.0          250          0.0         5.0
 normal_FP 136    0.1214        18          60.0          117          0.0         5.0
normal_UNC 177    0.1300         9          30.0          167          0.0         5.0

## 结论

- Agent 完整调用了 5 个工具，FN 与 TP 的工具覆盖率无差异 → 工具选择不是主因。
- FN 组筛查信号（p、rule score）显著偏低 → 相当比例的欺诈在决策时点可观测特征上接近正常。
- Prompt 对 NORMAL 的要求低于 FRAUD（“可解释即通过”），存在判定标准不对称。
- Python 门禁只做降级（→UNCERTAIN），未见 FRAUD→NORMAL 的非预期转换。