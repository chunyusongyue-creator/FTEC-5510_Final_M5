# Financial Risk Scenario Analysis (S1–S8)

**正式定义来源**：`M1/7_Member1_Final_Handoff/README.md` 第4.2节（S1–S8执行规则速查）及
`M1/7_Member1_Final_Handoff/code/policy_v1.2/rules.py`、`config.json`。本文不重新定义场景，不修改规则。

**FP/FN数据来源**：`M6_DELIVERY_V2/01_Error_Analysis/FP_FN_Scenarios.csv`（现有M6汇总；文件未标注具体seed，不能当作五seed聚合，也不能据此重算准确率）。下表计数均为该汇总文件中的G0/G1-R2/G2-R2/G3-R2行，格式 `G0 / G1 / G2 / G3`（FP, FN）。

| ID | 正式定义（摘要） | 欺诈模式 | 正常相似交易 | 相关ML特征 | 可用Agent工具 | 可观察证据 | 缺失证据 | 现有FP/FN（G0/G1/G2/G3） | 人工重点 | 未来能力 |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 金额偏离 | S1-R1：历史≥20，金额/中位数≥3或≥95分位；S1-R2：≥5且≥99分位；S1-R3：S1-R1且金额/余额≥0.50 | 大额异常支出、余额暴露 | 大额但符合客户经营/收入周期 | amount、amount_vs_customer_median、amount_percentile、balance_ratio | amount_deviation、recent_transactions | 当前金额、历史中位数、分位、近邻事件 | 资金来源、交易目的、收款方真实业务 | FP 63/55/61/54；FN 15/16/13/14 | 核对大额资金来源/用途、是否本人操作、经营背景 | 账户现金流、收入证明、收款方KYC |
| S2 短时异常 | S2-R1：窗口笔数≥P95或金额≥P95且≥2笔；S2-R2：间隔≤60秒、同收款人≥3、非确认重试；S2-R3：R1/R2成立且整数金额、限额接近≥0.90 | 短时高频、拆分、重复付款 | 客户集中付款/批量发薪 | txn_count_window、sum_amount_window、inter_arrival_sec、same_payee_count_window、round_amount_flag、limit_proximity | velocity、recent_transactions | 1h/24h笔数金额、近邻事件、整数/限额线索 | 付款指令来源、是否客户授权、批量业务背景 | FP 11/4/2/1；FN 0/0/0/0 | 核对付款批次、授权、收款人清单、是否受诱导 | 批量付款白名单、设备/指令绑定 |
| S3 收款关系 | S3-R1：首次付款10/首次且关系≤30天且过去30天≤1笔20；S3-R2：name partial 20/mismatch 30；S3-R3：首次或≤30天且资料变更/网络风险≥0.80 | 新收款人、名称不符、关系风险 | 新供应商但资料完整、正常新收款 | is_first_payee、beneficiary_age_days、payee_prior_txn_count_30d、payee_name_match_status、recent_payee_change、payee_network_risk | beneficiary_history、recent_transactions | 收款人在册/创建时间、历史付款、名称匹配、网络风险 | 收款人实际控制人、贸易背景、单据真伪 | FP 104/108/101/106；FN 1/1/3/1 | 核对合同/发票、收款人实控、名称不一致原因 | 企业工商/受益人穿透、发票核验 |
| S4 设备/会话 | S4-R1：设备变更/≤7天且session_risk≥0.60；S4-R2：登录失败≥3/新认证方式等；S4-R3：距离≥1000km且设备/会话风险 | 设备接管、异常登录、异地操作 | 换机、出差、正常新设备 | device_change_flag、device_age_days、session_risk、login_fail_count_1h、auth_method_novel、geo_distance_km、ip_country_novel | device_history、recent_transactions | 设备在册/年龄、设备历史、登录/认证事件、地理线索 | 设备实际持有人、客户当时位置/意愿 | FP 27/22/26/26；FN 1/2/2/2 | 联系客户核实设备/位置/是否本人操作 | 设备指纹、SIM/设备绑定、客户实时确认 |
| S5 资金流转 | S5-R1：入账至当前≤300秒且投影流出/流入≥0.80；S5-R2：S5-R1且来源数≥3、新收款人≥3 | 快进快出、资金归集/分散 | 正常资金调拨、同日收付 | funds_latency_sec、in_out_ratio、inflow_sum_window、projected_outflow_sum_window、source_counterparty_count、new_payee_count | recent_transactions、beneficiary_history、velocity | 入账/流出时间、来源数、新收款人、近邻事件 | 资金来源合法性、交易链最终受益人 | FP 40/28/27/28；FN 1/1/1/1 | 核查入账来源、资金链、是否代收代付 | 账户流水链、受益所有人、资金链路 |
| S6 跨境路径 | S6-R1：跨境且路径新颖性≥0.60（10/20）；S6-R2：跨境且路径金额≥2倍、银行风险≥0.60（20/30） | 异常跨境、路径/银行风险 | 正常跨境贸易、留学/旅游 | is_cross_border、corridor_novelty、amount_vs_corridor、beneficiary_bank_risk、payee_country | beneficiary_history、amount_deviation | 跨境标记、路径/金额、银行风险、收款人信息 | 贸易真实性、报关/发票、收款人实控 | FP 35/38/39/36；FN 8/8/8/8 | 核对跨境用途、单据、收款银行/受益人 | 报关单、贸易背景、跨境名单 |
| S7 诱导付款 | S7-R1：SCA成功+高紧迫+远程指导/冒充/施压；S7-R2：警示回应不确定/受压/坚持+紧急/可疑 | 受骗转账、冒充公检法/客服 | 正常紧急付款、真实客服联系 | instruction_urgency、customer_contact_context、customer_warning_response、sca_result | recent_transactions、beneficiary_history | 近期付款/收款人、交易模式 | 客户接触上下文、警示回应、是否受胁迫；五工具不直接提供完整S7语义 | FP 83/98/95/96；FN 9/6/7/5 | 电话/视频核实客户意愿、是否受诱导 | 客户交互日志、话术检测、实时人工介入 |
| S8 画像偏离 | S8-R1：历史≥20、类别新颖性≥0.70、时间新颖性≥0.70；S8-R2：历史≥20、金额/中位数≥3且超正常上界（20/30） | 类别/时间/金额偏离客户画像 | 新类别消费、季节性大额、合理异常 | category_novelty、time_novelty、amount_vs_customer_median、normal_amount_upper、customer_segment、stated_income | amount_deviation、recent_transactions、beneficiary_history | 金额/中位数、类别、时间、收款人 | 真实收入/职业变化、交易目的、家庭/经营背景 | FP 47/46/45/43；FN 4/4/4/4 | 核对客户画像变化、收入/经营证明、交易目的 | 客户画像更新、收入/职业数据、场景化解释 |

## 共同结论

- 金融风险特征能发现“异常”，但不能单独证明“欺诈”；S1–S8都是风险线索，不是法律/事实结论。
- 五工具能补充交易频率、金额偏离、收款人/设备历史和近邻事件；不能验证资金来源、贸易真实性、客户是否受诱导、收款人实控人、设备实际持有人等。
- S3/S7的FP较高，说明“新收款人/诱导”场景需要更强业务证据；S1/S2的FN相对低，但仍不能把覆盖等同于拦截。
- 表中FP/FN来自现有M6汇总文件；具体seed未在文件中标注，因此不能声称是五seed聚合，也不能用三笔新增案例推断总体准确率。
- `scenario_truth`仅用于离线评价，不是Agent输入；场景标签与模型判断之间不能表述为已证明因果。
