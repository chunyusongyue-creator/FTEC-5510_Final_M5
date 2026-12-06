# Research Limitations and Future Work

## 当前限制

1. **模拟数据**：交易、客户、设备、收款人及人工审核均为合成/模拟；不是真实银行员工审核研究。
2. **模拟人机协作**：G1/G2/G3的审核和采纳是受控概率模型（主参数80/70/10）；不是已部署真实标签验证系统。
3. **Evidence等级**：五个E1工具`verified=False`，不能提供E2/E3独立验证；支持pass的结构化放行条件通常无法仅靠五工具满足。
4. **历史字段缺失**：正式1191笔JSON未保存structured verdict、override reason、cited IDs、evidence sufficient；无法恢复严格Safety Verdict口径，也无法统计历史降级数量。
5. **Reference Label Accuracy**：54.41%/71.84%是reference label口径，不是安全门禁后的完整准确率。
6. **Context Engineering**：Legacy V1 Opt2正式路径不调用独立`v1_stats`；behavior statistics是post-hoc，不是原始LLM上下文。
7. **双输出未做用户实验**：代码产生双输出，但未验证真实人工看到Safety Warning后如何改变采纳行为。
8. **三笔案例非正式评价**：仅用于展示证据链，不能用于估计总体准确率或降级比例。
9. **D3 Agent**：D3只做ML评价；正式Agent调查为D1/D2共1191笔，D3未完成完整Agent调查。
10. **场景FP/FN**：M6现有分场景汇总未标注具体seed；不能当作五seed聚合，也不能据此重算总体指标。
11. **LLM非确定性**：在线LLM输出可能变化；Case C历史UNCERTAIN与本次Reference NORMAL不同，无法从正式记录恢复内部原因。
12. **业务成本**：token/延迟为历史运行测量；未做真实银行部署成本、队列容量或客户体验实验。

## 未来工作

- 保存完整structured verdict/override/cited IDs，使Safety Verdict准确率可计算。
- 为五工具增加E2/E3独立验证（银行流水、KYC/受益人、设备绑定、客户确认）。
- 设计真实人工工作台实验，测量双输出对审核时间、采纳率和误判的影响。
- 在真实或更高保真数据上验证场景规则及FP/FN。
- 对S3/S7增加贸易单据、收款人实控人、客户交互/诱导检测。
- 评估模型/提示版本漂移，建立冻结回归集。
- 将三笔案例扩展为可重复的演示协议，但不混入正式指标。
